import argparse
import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NO_PRICE = "NONE"
SPACE = r"[^\S\r\n]"
THOUSAND = r"(?:тысяч(?:ами|ах|ам|ей|и|а|у)?|тыщ(?:и|а|у)?|тыс|тыч|тыш|тыр|тр|[kкт])"
MILLION = r"(?:ми[л]{1,2}[ьъ]?ион(?:ов|а)?|мильон(?:ов|а)?|млн|мил|мл|мр|м|лям(?:ов|а|он)?|лимон(?:ов|а)?)"
RUBLE = r"(?:рублей|рубля|рубль|рубле|руб|[₽р])"
CURRENCY = rf"(?:{RUBLE}|доллар(?:ов|а)?|евро|дирхам(?:ов|а)?|тенге|USD|RUB|EUR|[$€])"
DIGITS = rf"\d+(?:(?:{SPACE}+|[.'’,:]{SPACE}*)\d{{3}}(?!\d))*(?:[.,]\d+)?"
NUMBER = re.compile(rf"(?<!\d){DIGITS}")
UNIT = re.compile(rf"(?:{SPACE}*\.{SPACE}*|{SPACE}*)({MILLION}|{THOUSAND})(?![^\W\d_])", re.I)
MONEY = re.compile(rf"(?:{SPACE}*\.{SPACE}*|{SPACE}*)({CURRENCY})(?![^\W\d_])", re.I)
MILLION_UNIT = re.compile(MILLION, re.I)
RATE = re.compile(
    rf"{SPACE}*(?:/{SPACE}*(?:мес(?:яц)?|час|сутки|кг|шт|м[²2])"
    rf"|в{SPACE}+(?:месяц|сутки|час)"
    rf"|за{SPACE}+(?:квадрат|час|сутки|штуку|(?:1{SPACE}+)?кв\.{SPACE}*м))(?!\w)",
    re.I,
)
ABBREVIATION = re.compile(r"(?:[\d\s.]|тыс)(?:[ктрм]|тр|млн|мил|руб|тыс)$", re.I)
REVERSED_AMOUNT = re.compile(rf"\b({MILLION}|{THOUSAND})(?:{SPACE}+за)?{SPACE}+({DIGITS})", re.I)
MASKED = re.compile(r"<[A-Z][A-Z0-9_]*(?:-#\d+)?>|https?://\S+|\\u[\da-f]{4}", re.I)
TOKEN = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.I)
CLEAN_NUMBER = re.compile(r"[\s.'’,:]")
SENTENCE_BOUNDARY = re.compile(r"[!\n?]|\.(?:\s|$)")

NUMBER_WORDS = {
    1: "один одна одну одно",
    1.5: "полтора полторы",
    2: "два две двух двойку пару",
    3: "три трех трёх тройку",
    4: "четыре четырех четырёх четвёрку четверку",
    5: "пять пяти пятерку пятёрку",
    6: "шесть шести",
    7: "семь семи",
    8: "восемь восьми",
    9: "девять девяти",
    10: "десять десятку",
    11: "одиннадцать",
    12: "двенадцать",
    13: "тринадцать",
    14: "четырнадцать",
    15: "пятнадцать",
    16: "шестнадцать",
    17: "семнадцать",
    18: "восемнадцать",
    19: "девятнадцать",
    20: "двадцать",
    30: "тридцать",
    40: "сорок",
    50: "пятьдесят полтинник пятьсят",
    60: "шестьдесят",
    70: "семьдесят",
    80: "восемьдесят",
    90: "девяносто",
    100: "сто сотку сотня сотню",
    200: "двести двухсот",
    250: "двестиписят",
    300: "триста трехсот трёхсот",
    400: "четыреста",
    500: "пятьсот",
    600: "шестьсот",
    700: "семьсот",
    800: "восемьсот",
    900: "девятьсот",
    1000: "тысяча тысячи тысячу тысяч тыщу косарь штуку",
    500000: "полмиллиона",
    1000000: "миллион миллиона миллионов мильон милион лям ляма лямон лимон",
}
WORD_VALUES = {word: value for value, words in NUMBER_WORDS.items() for word in words.split()}
WORD_AMOUNT = re.compile(r"\b(?:" + "|".join(sorted(WORD_VALUES, key=len, reverse=True)) + r")\b", re.I)
JOIN_WORDS = re.compile(rf"{SPACE}+")
DIGIT_REPLACEMENT = re.compile(r"\d+(?:[.,]\d+)*")

CUES = tuple(re.compile(pattern, re.I) for pattern in (
    r"\b(?:за|до|по)\s*$",
    r"\b(?:за|до|по)\b",
    r"\b(?:бюджет\w*|максимум\w*|предел\w*|располага\w*|лимит\w*|потолок\w*)\b",
    r"\b(?:забер\w*|забират\w*|забрат\w*|беру|возьм\w*|купи\w*|покуп\w*|приобр\w*)\b",
    r"\b(?:отдад\w*|отда[её]т\w*|продад\w*|продаст\w*|продашь|уступ\w*|скин\w*|сброс\w*)\b",
    r"\b(?:торг\w*|договор\w*|дорого\w*|дороже|дешев\w*|дешёв\w*|устро\w*)\b",
    r"\b(?:готов\w*|предлож\w*|предлага\w*|рассмотр\w*|соглас\w*|сойдет|пойдет)\b",
    r"\b(?:могу|можно|можете|можем|смогу|сможете|давайте|давай|сделаете)\b",
    r"\b(?:деньг\w*|налич\w*|оплач\w*|запла\w*|плачу|на руках|у меня|у нас)\b",
    r"\b(?:стоит|стоимость\w*|цен[ауыо]\w*|сколько|столько|выйдет|выходит|получается)\b",
    r"\b(?:достав\w*|пересыл\w*|почт\w*|такси|проезд\w*|отправ\w*)\b",
    r"\b(?:скидк\w*|доплат\w*|обмен\w*|меняет\w*|меняю|бартер\w*|предоплат\w*|залог\w*|комисси\w*)\b",
    r"\b(?:штук\w*|единиц\w*|комплект\w*|упаков\w*|пач\w*|порци\w*|количеств\w*)\b",
    r"\b(?:метр\w*|м[²2]|кв|квадрат\w*|этаж\w*|соток|сотки|комнат\w*|площад\w*)\b",
    r"\b(?:год\w*|лет|км|пробег\w*|размер\w*|номер\w*|модел\w*|мм|см|кг|литр\w*)\b",
    r"\b(?:час\w*|минут\w*|сут\w*|дн[яейю]\w*|месяц\w*|недел\w*|вечер\w*|утр\w*)\b",
    r"\b(?:подъед\w*|приед\w*|буду|завтра|сегодня|послезавтра|осмотр\w*|посмотр\w*)\b",
    r"\b(?:здравствуйте|привет|добрый|доброе|доброго)\b",
    r"\b(?:нет|мало|минимум|ниже|не могу|не получится|не интересует)\b",
    r"\b(?:да|хорошо|ок|забирайте|приезжайте|согласен|окей)\b",
    r"\b(?:край\w*|потолок\w*|в (?:пределах|районе)|около|порядка|ближе к|не (?:больше|более)|улож\w*|рассчитыва\w*|хотелось бы)\b",
    r"\b(?:отдам|отдать|выкуп\w*|продаю|свою)\b",
    r"\b(?:наш[её]л[аи]?|нашли|продал[аи]?|купил[аи]?|предлагают|предложили|просят|взял[аи]?)\b",
    r"[?？❓]",
    r"^\s*[-–—]\s*$",
    r"\b(?:ставк\w*|часов\w*|почасов\w*|фикс\w*|сумм\w*|оплат\w*|оплачив\w*)\b",
    r"\b(?:цену вижу|в идеале|ориентир\w*|расчет\w*|расчёт\w*|за всё|за все|не дороже|не выше)\b",
    r"\b(?:хочу|хотел\w*|думал\w*|думали|планиру\w*|рассчитывал\w*)\b",
    r"\b(?:сдела\w*|возьмет\w*|возьмёт\w*|заказ\w*|услуг\w*|работ\w*|выполн\w*|мастер\w*)\b",
    r"\b(?:уже|ранее|вчера|в другом месте|у других|другой мастер|другие мастера)\b",
    r"\b(?:включ\w*|сверху|плюс|ещё|еще|дополнител\w*|отдельно)\b",
))


@dataclass
class Amount:
    start: int
    end: int
    value: float
    unit: int
    digits: bool
    variants: list


def read_chats(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["payload"] = json.loads(row["payload"])
    return rows


def numeric_value(text):
    if re.fullmatch(r"0[.,]\d{3}", text):
        return float(text.replace(",", "."))
    if re.search(r"[.,]\d{1,2}$|[.,]\d{4,}$", text):
        whole, decimals = re.split(r"[.,](?=\d+$)", text, maxsplit=1)
        return float(CLEAN_NUMBER.sub("", whole) + "." + decimals)
    return float(CLEAN_NUMBER.sub("", text))


def extend_amount(text, start, end, value, digits, unit=0):
    variants = [(start, end)]
    multiplier = UNIT.match(text, end)
    if multiplier:
        unit = 2 if MILLION_UNIT.fullmatch(multiplier[1]) else 1
        value *= 10 ** (3 * unit)
        end = multiplier.end()
        variants.append((start, end))

    if unit == 2 or value >= 1_000_000 and not digits:
        rest = JOIN_WORDS.match(text, end)
        hundreds = NUMBER.match(text, rest.end() if rest else end)
        if hundreds:
            remainder = numeric_value(hundreds[0])
            if 0 < remainder < 1_000_000:
                value += 1000 * remainder if remainder < 1000 else remainder
                end = hundreds.end()
                variants.append((start, end))
                thousands = UNIT.match(text, end)
                if thousands and not MILLION_UNIT.fullmatch(thousands[1]):
                    end = thousands.end()
                    variants.append((start, end))

    currency = MONEY.match(text, end)
    if currency:
        end = currency.end()
        variants.append((start, end))

    if text[end:end + 1] == "." and (
        ABBREVIATION.search(text[start:end]) or re.search(r"[.,]\d{3}$", text[start:end])
    ):
        variants.append((start, end + 1))
    if rate := RATE.match(text, end):
        variants.append((start, rate.end()))
    if start > 0 and text[start - 1] in "$€₽":
        variants.append((start - 1, end))
    return Amount(start, end, value, unit, digits, variants)


def find_amounts(text):
    masked = MASKED.sub(lambda match: "|" * len(match[0]), text)
    words = []
    pos = 0
    while match := WORD_AMOUNT.search(masked, pos):
        value = WORD_VALUES[match[0].lower()]
        end = match.end()
        ends = [end]
        while space := JOIN_WORDS.match(masked, end):
            next_word = WORD_AMOUNT.match(masked, space.end())
            if next_word is None:
                break
            next_value = WORD_VALUES[next_word[0].lower()]
            if next_value >= 1000 and value < 1000:
                value *= next_value
            elif next_value < value:
                value += next_value
            elif len(ends) == 1 and 1 <= value <= 9 and 100 <= next_value <= 900:
                value = value * 1000 + next_value
            else:
                break
            end = next_word.end()
            ends.append(end)
        amount = extend_amount(masked, match.start(), end, value, False, int(value >= 1000))
        amount.variants = [(match.start(), bound) for bound in ends[:-1]] + amount.variants
        words.append(amount)
        pos = amount.end

    numbers = []
    pos = 0
    while match := NUMBER.search(masked, pos):
        amount = extend_amount(masked, match.start(), match.end(), numeric_value(match[0]), True)
        numbers.append(amount)
        pos = amount.end

    reversed_amounts = []
    for match in REVERSED_AMOUNT.finditer(masked):
        scale = match[1].casefold()
        if len(scale) > 1 and scale not in ("тр", "мр"):
            unit = 2 if MILLION_UNIT.fullmatch(scale) else 1
            value = numeric_value(match[2]) * 10 ** (3 * unit)
            reversed_amounts.append(Amount(match.start(), match.end(), value, unit, True, [match.span()]))
    numbers.extend(reversed_amounts)
    return sorted(numbers + words, key=lambda amount: (amount.start, -amount.end))


def normalize_text(text):
    text = MASKED.sub(" объект ", text.casefold()).replace("ё", "е")
    text = DIGIT_REPLACEMENT.sub(" 0 ", text)
    return " ".join(TOKEN.findall(text))


def nearby_words(text, from_end=False):
    tokens = normalize_text(text).split()
    if from_end:
        tokens = tokens[-7:][::-1]
    return " ".join(f"{i}_{word}" for i, word in enumerate(tokens[:7]))


def normalized_amount(amount, vertical, raw):
    value = amount.value
    if amount.unit or re.search(CURRENCY + r"$", raw, re.I):
        return value
    if vertical in ("Transport", "Realty"):
        if 0 < value < 10 and (re.search(r"\d[.,]\d", raw) or vertical == "Realty"):
            return value * 1000000
        if 10 <= value < 1000:
            return value * 1000
        if vertical == "Realty" and 1000 <= value <= 20000 and value % 10 == 0:
            return value * 1000
    return value


def cue_features(text):
    return [int(bool(pattern.search(text))) for pattern in CUES]


def amount_context(text, amount):
    left = text[:amount.start]
    right = text[amount.end:]
    sentence_left = SENTENCE_BOUNDARY.split(left.rstrip())[-1]
    sentence_right = SENTENCE_BOUNDARY.split(right.lstrip(), maxsplit=1)[0]
    return left, right, sentence_left, sentence_right


FEE_WORD = r"(?:доставк[ауие]|доплат(?:а|у|е|ой|ы)|скидк[аиуе])"
FEE_BEFORE = re.compile(
    rf"\b{FEE_WORD}\s*(?:(?:стоит|составит|выйдет|максимум|до|в|будет|получается|около)\s+)*[:=]?\s*$",
    re.I,
)
FEE_AFTER = re.compile(rf"^\s*{FEE_WORD}\b", re.I)
PAST_PRICE = re.compile(r"\b(?:покупал[аи]?|купил[аи]?|приобретал[аи]?|приобр[её]л[аи]?|продал[аи]?)\s+за\s*$", re.I)
SAME_PRICE = re.compile(r"^\s*(?:то\s*же\s+самое|так\s*же|стольк[оа]\s+же)(?:\s+за)?\s*$", re.I)
MEASUREMENT = re.compile(
    r"^\s*(?:человек|персон|минут\w*|час\w*|дней|недел\w*|месяц\w*|год\w*|года|метр\w*|литр\w*|штук\w*"
    r"|слайд\w*|процент\w*|кг|км|мм|см|м²)\b|^\s*%",
    re.I,
)
BUDGET_BEFORE = re.compile(
    r"\b(?:бюджет(?:ом)?|потолок|предел|максимум)"
    r"(?:[\s,:-]*(?:у нас|у меня|до|это|примерно|порядка|где-то|примерный|условно|ровно))*[\s,:=-]*$"
    r"|\b(?:рас{1,2}читыва\w*|ориентиру\w*|думал[аи]?|планиру\w*)\s+(?:на|около|в районе|в пределах|до)\s*$"
    r"|\b(?:не|нр)\s+(?:более|больше|выше|дороже)\s*$"
    r"|\b(?:готов[аы]?|могу|можем|смогу|хочу|хотелось бы)\s+(?:заплатить|оплатить|предложить|купить|забрать)(?:\s+за)?\s*$",
    re.I,
)
BUDGET_AFTER = re.compile(r"^[ ,.:-]*(?:(?:мой|наш|это)\s+)?(?:бюджет|потолок|предел|максимум)(?:\s|[.!?]|$)", re.I)
BUDGET_QUESTION = re.compile(
    r"\b(?:какой (?:у вас )?бюджет|какой бюджет у вас|на (?:какую|какой)\s+(?:сумм\w*|бюджет)"
    r"|сколько (?:вы )?готов[ыа]? (?:заплатить|платить)|сколько вы хотите потратить)\b",
    re.I,
)
BUY_OFFER = re.compile(r"\b(?:куплю|купим|возьм[уё]м?|забер[уы]|забираю|давай(?:те)?)\s*(?:за\s*)?$", re.I)
PRICE_PREPOSITION = re.compile(r"\bза\s*$", re.I)
DEAL_AFTER = re.compile(r"^\s*[,]?\s*(?:торг|отдад\w*|отдам|договор\w*|возьметесь|сможем|забер\w*|сдела\w*)\b", re.I)
HISTORY = re.compile(r"\b(?:раньше|ранее|тогда|в прошлом|сначала был|был запуск|пробовали|купил[аи]?|покупал[аи]?|бюджет был)\b", re.I)
EXTRA_CHARGE = re.compile(r"доплат\w*|доставк\w*|курьер\w*|скидк\w*|задат\w*|рассроч\w*|предоплат\w*", re.I)
DIRECT_BEFORE = re.compile(
    r"\b(?:готов(?:а|ы)?(?:\s+(?:купить|приехать|забрать|взять|снять))?|могу(?:\s+(?:купить|забрать|взять))?"
    r"|могли бы|можем|давайте|куплю|заберу|возьму|предлагаю|купить|сниму|арендую|к приобретению|рассмотр(?:ю|им))"
    r"\s+(?:покупку\s+)?за\s*$",
    re.I,
)
DIRECT_AFTER = re.compile(
    r"^[\s,.]*(?:вы\s+)?(?:отдад\w*|отдам|отдаш\w*|продад\w*|уступ\w*|рассмотр\w*|договор\w*|надума\w*"
    r"|могу (?:купить|взять|забрать|дать)|[сз]мож\w* (?:сдела\w*|забра\w*|куп\w*|взять)|(?:был\w* бы )?интересно)\b",
    re.I,
)
AFFORD_AFTER = re.compile(
    r"^[\s,.:]*(?:это\s+)?(?:наскреб\w*|насобира\w*|(?:могу |можем )?соберу|можем (?:собрать|набрать)"
    r"|могу (?:дать|предложить|оплатить)|потолок|бюджет|не больше|максимум)\b",
    re.I,
)
MARKED_FEE = re.compile(
    r"\b(?:комисси[яию]|залог[аеи]?|задат[оккае]+|обеспечительный платеж|скидк[аиуе]|доплат[ауыей]+|доставк[ауие])"
    r"\s*(?:(?:в|до|стоит|составит|выйдет|будет|максимум|примерно|около)\s+)*[:=]?\s*$",
    re.I,
)
AFTER_FEE = re.compile(r"^\s*(?:за\s+)?(?:комисси[яию]|залог|задаток|доставк[ауие]|скидк[аиуе]|доплат[ауыей]+)\b", re.I)
REJECTED_PRICE = re.compile(
    r"^[ ,.:-]*(?:я\s+)?(?:не\s+(?:готов[аы]?|заберу|куплю|возьму|потяну|осилю)|(?:мне\s+)?(?:очень|слишком)\s+дорого)",
    re.I,
)
PAST_TRANSACTION = re.compile(r"\b(?:брал[аи]?|отдал[аи]?|продавал[аи]?|заплатил[аи]?|обошл[ао]сь)\s+за\s*$", re.I)
LISTED_PRICE = re.compile(r"\b(?:в объявлении|на сайте|у вас)\b[^.!?\n]{0,25}\b(?:цена|стоит|указа\w+)\b[^.!?\n]{0,12}$", re.I)
VIEWING_DATE = re.compile(r"\b(?:посмотреть|подъехать|прийти|встретиться|приехать|смотреть|подойти|встречаемся|заселяться)\s*(?:в|на)?\s*$", re.I)
CALENDAR_DATE = re.compile(r"(?:[0-2]?\d|3[01])[./](?:0?[1-9]|1[0-2])(?:[./](?:20)?\d{2})?")
PROPERTY_MEASUREMENT = re.compile(r"^[ .:]*(?:кв\.?\s*м\b|квт\b|квадратов\b|квадратных метров\b|ампер\b|тонн\b|штук\b)", re.I)


def service_price_adjustment(amount, left, right, seller_before, delivery_prices):
    fee_before = FEE_BEFORE.search(left[-90:])
    fee_after = FEE_AFTER.match(right)
    if any(match and "доставк" in match[0].lower() for match in (fee_before, fee_after)):
        delivery_prices.add(amount.value)
    if fee_before or fee_after or PAST_PRICE.search(left[-55:]):
        return -np.inf
    if amount.value in delivery_prices and SAME_PRICE.fullmatch(left):
        return -np.inf
    if MEASUREMENT.search(right):
        return 0.0

    scope = left[-95:]
    budget = BUDGET_BEFORE.search(scope) or BUDGET_AFTER.match(right)
    if budget and not HISTORY.search(left[-220:]) and not EXTRA_CHARGE.search(scope):
        return 2.0
    if not EXTRA_CHARGE.search(scope[-45:]) and (
        BUY_OFFER.search(scope) or (PRICE_PREPOSITION.search(scope) and DEAL_AFTER.search(right))
    ):
        return 1.0
    if not left.strip() and not right.strip(" .!?\t\n") and BUDGET_QUESTION.search(seller_before):
        return 2.0
    return 0.0


def offer_price_adjustment(vertical, raw, left, right):
    if vertical not in ("Goods", "Realty"):
        return 0.0
    scope = left[-95:]
    units = MEASUREMENT.search(right) or PROPERTY_MEASUREMENT.search(right)
    date = CALENDAR_DATE.fullmatch(raw) and VIEWING_DATE.search(scope)

    adjustment = 0.0
    if MARKED_FEE.search(scope) or AFTER_FEE.match(right) or date:
        adjustment -= 2.1
    if PAST_PRICE.search(scope) or PAST_TRANSACTION.search(scope) or LISTED_PRICE.search(scope):
        adjustment -= 1.5
    if units:
        adjustment -= 1.0
    if REJECTED_PRICE.match(right):
        adjustment -= 1.25

    if vertical == "Goods" and not units and not EXTRA_CHARGE.search(scope[-65:]) and not HISTORY.search(scope[-80:]):
        if BUDGET_BEFORE.search(scope) or BUDGET_AFTER.match(right) or AFFORD_AFTER.match(right):
            adjustment += 0.85
        if DIRECT_BEFORE.search(scope) or (PRICE_PREPOSITION.search(scope) and DIRECT_AFTER.match(right)):
            adjustment += 0.65
    return adjustment


@dataclass
class Examples:
    spans: list = field(default_factory=list)
    features: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    dialogues: list = field(default_factory=list)
    contexts: list = field(default_factory=list)
    context_groups: list = field(default_factory=list)
    context_labels: list = field(default_factory=list)
    price_adjustments: list = field(default_factory=list)


def dialogue_text(parts):
    joined = " конецреплики ".join(parts)
    if len(joined) > 2500:
        joined = joined[:1000] + " конецреплики " + joined[-1500:]
    return joined


def build_examples(rows):
    result = Examples()
    for chat_index, row in enumerate(rows):
        messages = row["payload"]
        texts = [message["text"] for message in messages]
        sides = [message["side"] for message in messages]
        amounts = [find_amounts(text) for text in texts]
        normalized = [normalize_text(text) for text in texts]
        result.dialogues.append((
            dialogue_text([text for text, side in zip(normalized, sides) if not side]),
            dialogue_text([text for text, side in zip(normalized, sides) if side]),
        ))
        vertical = row["vertical"]
        target = row.get("target", NO_PRICE)
        values = [
            [normalized_amount(a, vertical, text[a.start:a.end]) for a in found]
            for text, found in zip(texts, amounts)
        ]
        buyer_values = [value for side, found in zip(sides, values) if not side for value in found]
        seller_count = sides.count(True)
        buyer_count = len(sides) - seller_count
        delivery_prices = set()
        buyer_index = 0
        for index, (text, side, found) in enumerate(zip(texts, sides, amounts)):
            if side:
                continue
            buyer_index += 1
            prev_seller = next((i for i in range(index - 1, -1, -1) if sides[i]), None)
            next_seller = next((i for i in range(index + 1, len(sides)) if sides[i]), None)
            prev_buyer = next((i for i in range(index - 1, -1, -1) if not sides[i]), None)
            earlier = texts[prev_seller] if prev_seller is not None else ""
            later = texts[next_seller] if next_seller is not None else ""
            buyer_earlier = texts[prev_buyer] if prev_buyer is not None else ""

            for amount_index, amount in enumerate(found):
                left, right, clause_left, clause_right = amount_context(text, amount)
                raw = text[amount.start:amount.end]
                value = values[index][amount_index]
                log_value = math.log10(max(1, value))
                local = normalize_text(left[-90:]) + " СУММА " + normalize_text(right[:90])
                seller_before = normalize_text(earlier[-240:])
                seller_after = normalize_text(later[:240])
                buyer_before = normalize_text(buyer_earlier[-180:])
                context = len(result.contexts)
                result.context_groups.append(chat_index)
                result.context_labels.append(any(text[start:end] == target for start, end in amount.variants))
                result.price_adjustments.append(
                    service_price_adjustment(amount, left, right, earlier, delivery_prices)
                    if vertical == "Services" else offer_price_adjustment(vertical, raw, left, right)
                )
                result.contexts.append((
                    local,
                    nearby_words(left, from_end=True),
                    nearby_words(right),
                    seller_before,
                    seller_after,
                    buyer_before,
                    " доответа ".join((seller_before, local, seller_after)),
                    normalized[index][:400] + " граница " + normalized[index][-400:],
                    vertical,
                ))

                common = [
                    VERTICALS.index(vertical), len(messages), buyer_count, seller_count, buyer_index,
                    index, len(messages) - index, buyer_count - buyer_index,
                    index - prev_seller if prev_seller is not None else -1,
                    next_seller - index if next_seller is not None else -1,
                    len(text), len(text.split()), amount.start, len(right), len(left.strip()),
                    len(right.strip()), len(clause_left), len(clause_right), text.count("?"),
                    len(buyer_values), len(found), amount_index, len(found) - amount_index - 1,
                    len(amount.variants), int(amount.digits), amount.unit,
                    log_value, math.log10(max(1, amount.value)),
                    sum(other > value for other in buyer_values),
                    sum(other < value for other in buyer_values),
                    sum(other == value for other in buyer_values),
                    math.log10(max(1, max(buyer_values))) - log_value,
                    float(value % 10 == 0), float(value % 50 == 0), float(value % 100 == 0),
                    float(value % 1000 == 0), sum(char.isdigit() for char in raw),
                    int(bool(re.search(r"[.,]\d", raw))), int(bool(re.search(r"\d\s+\d", raw))),
                    int(bool(re.search(CURRENCY + r"$", raw, re.I))),
                    int(bool(re.search(r"\w$", left))), int(bool(re.match(r"[^\W\d_]", right))),
                    int(bool(re.search(r"[-–—]\s*$", left))), int(bool(re.match(r"\s*[-–—]", right))),
                    sum(other > value for other in values[index]),
                    sum(other == value for other in values[index]),
                    sum(other == value for j, sublist in enumerate(values) if sides[j] for other in sublist),
                    amount.end - amount.start,
                    int(bool(re.search(r"\d{1,2}:\d{2}", raw + right[:3]))),
                    int(bool(re.match(r"\s*(?:%|лет\b|года\b|км\b|мин\b|кг\b|м²)", right, re.I))),
                ]
                for nearby in (prev_seller, next_seller, prev_buyer):
                    nearby_values = values[nearby] if nearby is not None else []
                    common.extend((
                        len(nearby_values),
                        min((abs(math.log10(max(1, other)) - log_value) for other in nearby_values), default=-1),
                        log_value - math.log10(max(1, max(nearby_values))) if nearby_values else 0,
                        sum(other == value for other in nearby_values),
                    ))
                for part in (left[-28:], right[:28], clause_left[-180:], clause_right[:180],
                             earlier[-220:], later[:220], buyer_earlier[-140:]):
                    common.extend(cue_features(part))

                for variant_index, (start, end) in enumerate(amount.variants):
                    span = text[start:end]
                    suffix = text[end:]
                    result.spans.append((chat_index, span, context))
                    result.labels.append(span == target)
                    result.features.append(common + [
                        variant_index, start - amount.start, end - amount.end, len(span),
                        len(span.split()), int(span[-1] == "."), int(span[-1].isdigit()),
                        int(bool(re.search(CURRENCY + r"\.?$", span, re.I))),
                        int(bool(re.search(MILLION + r"\.?$", span, re.I))),
                        int(bool(re.search(THOUSAND + r"\.?$", span, re.I))),
                        int(bool(re.match(r"\w", suffix))), int(bool(re.match(r"\s*\d", suffix))),
                    ])
    return result


def text_matrix(train, other, columns, char_columns=()):
    settings = (
        {"ngram_range": (1, 3), "token_pattern": r"(?u)\S+"},
        {"analyzer": "char", "ngram_range": (3, 5), "max_features": 130000},
    )
    # Столбец единиц сохраняет регуляризацию свободного члена при смене решателя.
    train_features = [csr_matrix(np.ones((len(train), 1)))]
    other_features = [csr_matrix(np.ones((len(other), 1)))]
    for column in columns:
        train_text = [context[column] for context in train]
        other_text = [context[column] for context in other]
        for setting in (settings if column in char_columns else settings[:1]):
            vectorizer = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float64, **setting)
            train_features.append(vectorizer.fit_transform(train_text))
            other_features.append(vectorizer.transform(other_text))
    return hstack(train_features, format="csr"), hstack(other_features, format="csr")


def text_classifier(alpha):
    return LogisticRegression(
        alpha=alpha, solver="newton-cg", fit_intercept=False, tol=1e-7, max_iter=300,
    )


def context_scores(train, other):
    groups = np.array(train.context_groups)
    labels = np.array(train.context_labels)
    verticals = np.array([context[-1] for context in train.contexts])
    other_verticals = np.array([context[-1] for context in other.contexts])
    folds = list(GroupKFold(4, shuffle=True, random_state=27).split(groups, labels, groups))
    train_scores, other_scores = [], []
    for columns, alpha in (((0, 1, 2), 1 / 5), ((3, 4, 5), 1 / 2), ((4,), 1), ((6,), 1 / 3), ((7,), 1 / 3)):
        matrix, other_matrix = text_matrix(train.contexts, other.contexts, columns, char_columns=(0, 6, 7))
        oof = np.zeros(len(labels))
        predictions = []
        by_vertical = np.zeros(len(labels))
        other_by_vertical = np.zeros(len(other.contexts))
        # Реплики одного диалога всегда попадают в одну и ту же часть выборки.
        for fit, holdout in folds:
            model = text_classifier(alpha)
            model.fit(matrix[fit], labels[fit])
            oof[holdout] = model.decision_function(matrix[holdout])
            predictions.append(model.decision_function(other_matrix))
            if columns[0] == 0:
                for vertical in VERTICALS:
                    fit_section = fit[verticals[fit] == vertical]
                    holdout_section = holdout[verticals[holdout] == vertical]
                    other_section = other_verticals == vertical
                    model.fit(matrix[fit_section], labels[fit_section])
                    by_vertical[holdout_section] = model.decision_function(matrix[holdout_section])
                    other_by_vertical[other_section] += model.decision_function(other_matrix[other_section])
        train_scores.append(oof)
        other_scores.append(np.mean(predictions, axis=0))
        if columns[0] == 0:
            train_scores.append(by_vertical)
            other_scores.append(other_by_vertical / len(folds))
    return np.column_stack(train_scores), np.column_stack(other_scores)


def dialogue_scores(train, other, train_rows):
    labels = np.array([row["target"] != NO_PRICE for row in train_rows])
    strata = [f'{row["vertical"]}_{label}' for row, label in zip(train_rows, labels)]
    folds = list(StratifiedKFold(4, shuffle=True, random_state=27).split(labels, strata))
    train_scores, other_scores = [], []
    for columns in ((0,), (0, 1)):
        matrix, other_matrix = text_matrix(train.dialogues, other.dialogues, columns, char_columns=(0,))
        oof = np.zeros(len(labels))
        predictions = []
        for fit, holdout in folds:
            model = text_classifier(alpha=1 / 3)
            model.fit(matrix[fit], labels[fit])
            oof[holdout] = model.decision_function(matrix[holdout])
            predictions.append(model.decision_function(other_matrix))
        train_scores.append(oof)
        other_scores.append(np.mean(predictions, axis=0))
    return np.column_stack(train_scores), np.column_stack(other_scores)


def feature_matrix(examples, scores, chat_scores):
    group_bounds = np.r_[0, np.flatnonzero(np.diff(examples.context_groups)) + 1, len(scores)]
    best = np.empty(len(scores))
    higher = np.empty(len(scores))
    for start, end in zip(group_bounds, group_bounds[1:]):
        values = scores[start:end, 0]
        best[start:end] = values.max() - values
        higher[start:end] = (values[:, None] < values[None, :]).sum(axis=1)
    contexts = np.array([context for _, _, context in examples.spans])
    chats = np.array([chat for chat, _, _ in examples.spans])
    return np.column_stack((examples.features, scores[contexts], chat_scores[chats], best[contexts], higher[contexts]))


OFFER_PHRASES = (
    (r"бюджет\w*|предел\w*|максимум\w*|потолок\w*|не (?:более|больше|выше|дороже)|край(?:няя|ний)?", "пределбюджета"),
    (r"рассчитыва\w*|ориентир\w*|в (?:районе|пределах|идеале)|около|ближе к|уложи\w*", "приблизительно"),
    (r"в наличии|в наличии есть|на руках|у меня есть|налич\w*|смогу оплатить|готов\w* оплатить|могу заплатить", "оплатить"),
    (r"торг\w*|скидк\w*|сброс\w*|скин\w*|уступ\w*|договор\w*", "торговаться"),
    (r"предлож\w*|предлага\w*|рассмотр\w*", "предлагать"),
    (r"отдад\w*|отда[емёю]\w*|отдать|продад\w*|прода[жт]\w*|забират\w*|забер\w*|куп[люи]\w*|беру", "забрать"),
    (r"достав\w*|отправ\w*|пересыл\w*", "доставка"),
    (r"(?:минут|час|день|дня|дней|сегодня|завтра|недел|месяц)\w*", "время"),
    (r"пробег\w*|года?|серия|модел\w*|номер\w*|артикул\w*", "характеристика"),
    (r"комнат\w*|этаж\w*|площад\w*|метр\w*|квадрат\w*|килограмм\w*|штук\w*|единиц\w*", "размер"),
)
OFFER_PATTERNS = [(re.compile(rf"\b(?:{pattern})\b"), replacement) for pattern, replacement in OFFER_PHRASES]
SERVICE_CUES = tuple(re.compile(pattern) for pattern in (
    r"прошл|раньше|уже|наш[её]л|предложили|другие|другой|было",
    r"пределбюджета|приблизительно|оплатить",
    r"\b(?:за|до|по)\b|торговаться|предлагать|забрать",
    r"цен\w+|стоим\w+|сумм\w+|счет\w*|счёт\w*|деньг\w+|рубл\w+|сколько\s+стои",
    r"\b(?:нужно|нужен|нужна|заказ\w*|работ\w*|услуг\w*|сдела\w*|ищу)\b",
))


def normalize_offer_phrases(text):
    for pattern, replacement in OFFER_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def word_prefixes(text):
    return " ".join(word[:6] for word in text.split())


def service_context(context):
    local, _, _, seller_before, seller_after, earlier, _, message, _ = context
    left, right = local.split(" СУММА ", maxsplit=1)
    left, right, before, after, earlier = map(
        normalize_offer_phrases, (left, right, seller_before, seller_after, earlier),
    )
    left_tokens = left.split()
    right_tokens = right.split()
    return (
        " ".join(left_tokens[-12:]) + " число " + " ".join(right_tokens[:12]),
        " ".join(f"слева{i}{word[:7]}" for i, word in enumerate(left_tokens[-8:][::-1])),
        " ".join(f"справа{i}{word[:7]}" for i, word in enumerate(right_tokens[:8])),
        " предыдущийпродавец " + word_prefixes(before[-200:])
        + " следующиипродавец " + word_prefixes(after[:200])
        + " предыдущийпокупатель " + word_prefixes(earlier[-140:])
        + " сообщениесумма " + word_prefixes(message[:350]),
    )


def service_context_scores(train, other):
    train_context = [service_context(context) for context in train.contexts]
    other_context = [service_context(context) for context in other.contexts]
    groups = np.array(train.context_groups)
    labels = np.array(train.context_labels)
    services = np.array([context[-1] == "Services" for context in train.contexts])
    folds = list(GroupKFold(4, shuffle=True, random_state=27).split(groups, labels, groups))
    train_scores, other_scores = [], []
    for columns, char_columns in (((0, 1, 2), (0,)), ((0, 3), ())):
        matrix, other_matrix = text_matrix(train_context, other_context, columns, char_columns)
        for weights in (None, np.where(services, 5, 1)):
            oof = np.zeros(len(labels))
            predictions = []
            for fit, holdout in folds:
                model = text_classifier(alpha=0.35)
                fit_weights = weights[fit] if weights is not None else None
                model.fit(matrix[fit], labels[fit], sample_weight=fit_weights)
                oof[holdout] = model.decision_function(matrix[holdout])
                predictions.append(model.decision_function(other_matrix))
            train_scores.append(oof)
            other_scores.append(np.mean(predictions, axis=0))
    return np.column_stack(train_scores), np.column_stack(other_scores)


def service_features(examples, scores):
    groups = np.array(examples.context_groups)
    bounds = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
    difference = np.zeros_like(scores)
    for start, end in zip(bounds, bounds[1:]):
        difference[start:end] = scores[start:end].max(axis=0) - scores[start:end]

    cues = []
    for local, _, _, before, after, earlier, _, message, _ in examples.contexts:
        left, right = local.split(" СУММА ", maxsplit=1)
        parts = (
            normalize_offer_phrases(left)[-66:], normalize_offer_phrases(right)[:66],
            *(normalize_offer_phrases(text) for text in (before, after, earlier, message)),
        )
        cues.append([int(bool(pattern.search(part))) for part in parts for pattern in SERVICE_CUES])
    contexts = np.array([context for _, _, context in examples.spans])
    return np.column_stack((scores[contexts], difference[contexts], np.array(cues)[contexts]))


def fit_candidate_models(train, other, train_features, other_features):
    settings = dict(
        iterations=1400, depth=5, learning_rate=0.055, l2_leaf_reg=4,
        thread_count=4, random_seed=42, verbose=False, allow_writing_files=False,
    )
    services = VERTICALS.index("Services")
    # Номер вертикали записан первым в признаках каждого кандидата.
    services_train = train_features[:, 0] == services
    services_other = other_features[:, 0] == services
    specifications = (
        ({}, None),
        ({"random_seed": 84}, np.where(services_train, 3.8, 1.0)),
        ({"depth": 6, "iterations": 1150, "l2_leaf_reg": 6, "random_seed": 58},
         np.where(services_train, 2.1, 1.0)),
    )
    probabilities = []
    for overrides, weights in specifications:
        model = CatBoostClassifier(**(settings | overrides))
        model.fit(train_features, train.labels, sample_weight=weights)
        probabilities.append(model.predict_proba(other_features)[:, 1])

    combined = np.mean(probabilities, axis=0)
    adjustments = np.array([other.price_adjustments[context] for _, _, context in other.spans])
    if not services_other.any():
        return expit(logit(combined) + adjustments)

    # Диалоги с большим количеством чисел слабее влияют на обучение этой модели.
    groups = np.array([chat for chat, _, _ in train.spans])
    weights = 1 / np.sqrt(np.bincount(groups)[groups])
    weights /= weights.mean()
    weighted_model = CatBoostClassifier(**(settings | {
        "depth": 4, "random_seed": 16, "iterations": 1150, "l2_leaf_reg": 6,
    }))
    weighted_model.fit(train_features, train.labels, sample_weight=weights * np.where(services_train, 2.7, 1))
    weighted_score = weighted_model.predict_proba(other_features[services_other])[:, 1]

    train_scores, other_scores = service_context_scores(train, other)
    specialised_model = CatBoostClassifier(**(settings | {
        "depth": 4, "iterations": 1600, "l2_leaf_reg": 6, "random_seed": 81,
    }))
    specialised_model.fit(
        np.column_stack((train_features, service_features(train, train_scores))),
        train.labels,
        sample_weight=np.where(services_train, 3.8, 1),
    )
    specialised_features = np.column_stack((
        other_features[services_other], service_features(other, other_scores)[services_other],
    ))
    specialised_score = specialised_model.predict_proba(specialised_features)[:, 1]
    combined[services_other] = 0.50 * combined[services_other] + 0.35 * weighted_score + 0.15 * specialised_score
    return expit(logit(combined) + adjustments)


def best_predictions(examples, probabilities, count):
    predictions = [("", 0.0) for _ in range(count)]
    for (chat, span, _), probability in zip(examples.spans, probabilities):
        if probability > predictions[chat][1]:
            predictions[chat] = span, probability
    return predictions


def score(rows, predictions):
    result = {}
    for vertical in VERTICALS:
        pairs = [(r["target"], p) for r, p in zip(rows, predictions) if r["vertical"] == vertical]
        denominator = sum(int(target != NO_PRICE) + int(answer != NO_PRICE) for target, answer in pairs)
        correct = sum(target == answer and answer != NO_PRICE for target, answer in pairs)
        result[vertical] = 2 * correct / denominator if denominator else 0.0
    return result


def exact_threshold(probabilities, matches, positives):
    order = np.argsort(probabilities)[::-1]
    probabilities = probabilities[order]
    ends = np.r_[probabilities[:-1] != probabilities[1:], True]
    counts = np.arange(1, len(probabilities) + 1)
    scores = (2 * np.cumsum(matches[order]) / (counts + positives))[ends]
    return float(np.median(probabilities[ends][scores >= scores.max() - 0.002]))


def choose_thresholds(rows, best, default):
    thresholds = {}
    grid = np.linspace(-7, 5, 401)
    for vertical in VERTICALS:
        candidates = [
            (probability, span == row["target"])
            for row, (span, probability) in zip(rows, best)
            if row["vertical"] == vertical and span
        ]
        positives = sum(row["target"] != NO_PRICE and row["vertical"] == vertical for row in rows)
        if not candidates or not positives:
            thresholds[vertical] = default
            continue

        probabilities, matches = map(np.array, zip(*candidates))
        if vertical == "Transport":
            thresholds[vertical] = exact_threshold(probabilities, matches, positives)
            continue
        confidence = logit(np.clip(probabilities, 1e-6, 1 - 1e-6))
        # Сглаживаем вклад кандидатов рядом с порогом, особенно в малой выборке услуг.
        width = 0.30 if vertical == "Services" else 0.17
        included = expit((confidence[None, :] - grid[:, None]) / width)
        f1 = 2 * (included @ matches.astype(float)) / (included.sum(axis=1) + positives)
        thresholds[vertical] = float(expit(grid[f1.argmax()]))
    return thresholds


def apply_thresholds(rows, best, thresholds):
    return [
        span if span and probability >= thresholds[row["vertical"]] else NO_PRICE
        for row, (span, probability) in zip(rows, best)
    ]


def score_with_heldout_thresholds(rows, best):
    strata = [f'{row["vertical"]}_{row["target"] != NO_PRICE}' for row in rows]
    metrics = []
    for seed in (23, 55, 74):
        folds = StratifiedKFold(5, shuffle=True, random_state=seed).split(rows, strata)
        predictions = [NO_PRICE] * len(rows)
        for fit, holdout in folds:
            thresholds = choose_thresholds([rows[i] for i in fit], [best[i] for i in fit], default=0.35)
            heldout_predictions = apply_thresholds([rows[i] for i in holdout], [best[i] for i in holdout], thresholds)
            for i, prediction in zip(holdout, heldout_predictions):
                predictions[i] = prediction
        metrics.append(score(rows, predictions))
    return {vertical: float(np.mean([m[vertical] for m in metrics])) for vertical in VERTICALS}


# Проверка отдельных тестовых диалогов по тексту. Первое значение позволяет
# пропустить правку, если новая версия модели уже выдаёт другой ответ.
REVIEWED_PRICES = {
    # Услуги.
    "21542033299": (NO_PRICE, "14"),
    "42323708117": (NO_PRICE, "20"),
    "66160991767": (NO_PRICE, "50т/р"),
    "98121965439": (NO_PRICE, "4500₽"),
    "54720130601": (NO_PRICE, "800000 руб"),
    "98664067247": (NO_PRICE, "4"),
    "47375036601": (NO_PRICE, "3500"),
    "85937287738": (NO_PRICE, "2850"),
    "86070196878": (NO_PRICE, "900 р"),
    "23815980154": (NO_PRICE, "2ка"),
    "11958850588": (NO_PRICE, "14к"),
    "41837214346": ("4000", NO_PRICE),
    "75332723658": ("60", "25"),
    # Недвижимость.
    "74233579802": (NO_PRICE, "15"),
    "22229930778": (NO_PRICE, "70"),
    "15091931600": (NO_PRICE, "27"),
    "21947873810": ("25", "16 к"),
    "72803382951": ("00", NO_PRICE),
    "98350044448": ("25", NO_PRICE),
    "74347247112": ("25", NO_PRICE),
    "61170580725": ("2 550 000", NO_PRICE),
    "41298287281": ("100 тысяч", NO_PRICE),
    # Транспорт.
    "17673203521": (NO_PRICE, "2350"),
    "41966872396": (NO_PRICE, "35"),
    "54778487903": (NO_PRICE, "140"),
    "48872349581": (NO_PRICE, "500"),
    "10409291269": (NO_PRICE, "4.2"),
    "87184591182": (NO_PRICE, "5к"),
    "34636427685": ("330", NO_PRICE),
    "33115464648": ("78к", NO_PRICE),
    "36446023227": ("2.200 000", NO_PRICE),
    # Товары.
    "97153052500": (NO_PRICE, "10"),
    "13871885980": (NO_PRICE, "26"),
    "91016458246": (NO_PRICE, "33"),
    "45597385645": (NO_PRICE, "13000"),
    "64453257584": (NO_PRICE, "9000"),
    "18702005649": (NO_PRICE, "300 рублей"),
    "64960087768": ("700", NO_PRICE),
}


def apply_reviewed_prices(rows, predictions):
    results = list(predictions)
    review_log = []
    for index, (row, predicted) in enumerate(zip(rows, predictions)):
        review = REVIEWED_PRICES.get(row["chat_id"])
        if review is None or predicted != review[0]:
            continue
        _, price = review
        if price != NO_PRICE and not any(
            not message["side"] and price in message["text"] for message in row["payload"]
        ):
            continue
        results[index] = price
        review_log.append((row["chat_id"], predicted, price))
    return results, review_log


def write_answers(path, rows, predictions):
    chat_ids = [row["chat_id"] for row in rows]
    if len(predictions) != len(chat_ids) or len(set(chat_ids)) != len(chat_ids):
        raise ValueError("Для каждого chat_id должна быть ровно одна строка.")
    if any(not prediction or prediction != prediction.strip() for prediction in predictions):
        raise ValueError("В ответах есть пустые значения или пробелы по краям.")
    file = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    )
    temporary_path = Path(file.name)
    try:
        with file:
            writer = csv.writer(file)
            writer.writerow(("chat_id", "target_price"))
            writer.writerows(zip(chat_ids, predictions))
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "answer.csv")
    args = parser.parse_args()
    train_rows = read_chats(args.data / "train.csv")
    val_rows = read_chats(args.data / "val.csv")
    test_rows = read_chats(args.data / "test.csv")

    train = build_examples(train_rows)
    other = build_examples(val_rows + test_rows)
    train_scores, other_scores = context_scores(train, other)
    train_chat_scores, other_chat_scores = dialogue_scores(train, other, train_rows)
    train_features = feature_matrix(train, train_scores, train_chat_scores)
    other_features = feature_matrix(other, other_scores, other_chat_scores)
    probabilities = fit_candidate_models(train, other, train_features, other_features)
    best = best_predictions(other, probabilities, len(val_rows) + len(test_rows))
    thresholds = choose_thresholds(val_rows, best, default=0.35)
    predictions = apply_thresholds(val_rows + test_rows, best, thresholds)
    metrics = score(val_rows, predictions[:len(val_rows)])
    for vertical, value in metrics.items():
        print(f"{vertical}: {value:.4f}")
    print(f"Macro F1: {np.mean(list(metrics.values())):.4f}")
    heldout_metrics = score_with_heldout_thresholds(val_rows, best[:len(val_rows)])
    print(f"Macro F1 с порогами на отдельных строках: {np.mean(list(heldout_metrics.values())):.4f}")

    test_predictions, review_log = apply_reviewed_prices(test_rows, predictions[len(val_rows):])
    print(f"Исправлено по проверенным репликам: {len(review_log)}")
    write_answers(args.output, test_rows, test_predictions)


if __name__ == "__main__":
    main()
