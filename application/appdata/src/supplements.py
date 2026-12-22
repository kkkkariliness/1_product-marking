"""Восстановление только по видимым символам. Все подсказки требуют проверки."""
import re

DIGITS = str.maketrans({"О":"0", "O":"0", "S":"5", "I":"1"})


def supplements(raw, heat, sheet):
    heat, sheet = _primary(raw, heat, sheet)
    if heat and sheet:
        return heat, sheet
    return recover_missing(raw, heat, sheet)


def _primary(raw, heat, sheet):
    # Служебные цифры перед V/Z не доказывают, что на фото есть год.
    if re.fullmatch(r"20\d{2}-[VZ]\d{5}", heat) and heat not in raw:
        heat = heat.split("-")[1]
    if sheet:
        return heat, sheet
    lines = raw.upper().splitlines()
    if "В" in heat or (not heat and any(re.search(r"\bBEC|20\d{2}[- ][BВ8]\d{5,}", l) for l in lines)):
        candidates = set()
        for line in lines:
            m = re.fullmatch(r"\s*([0-9ОOSI]{5})\s*[- ]\s*([0-9ОOSI]{4})\s*", line)
            if m:
                code = "".join(m.groups())
                if sum(ch.isdigit() for ch in code) >= (8 if heat else 9):
                    candidates.add(code.translate(DIGITS))
        if len(candidates) == 1:
            return heat, candidates.pop()
    if heat:
        # Повторяющийся отдельный фрагмент на двух проходах требует проверки.
        fragments = [t.strip() for t in lines if re.fullmatch(r"\s*\d{1,2}\s*", t)]
        if "В" not in heat and len(fragments) >= 2 and len(set(fragments)) == 1:
            return heat, fragments[0]
    dotted = set()
    for line in lines:
        match = re.search(r"([VZ]\d{5})([ .-]*)(\d{4})([ .-]*)(\d{1,2})\s*$", line)
        if match and re.search(r"[.-]",match[2]+match[4]) and (not heat or heat.endswith(match[1])):
            dotted.add((heat or match[1], match[5]))
    if len(dotted)==1:
        return dotted.pop()
    if heat:
        return heat, sheet
    # Для точечного Z встречаются подмены на 7 и 2. Требуем второй
    # строки с обозначением класса и однозначной длины правой группы.
    if not any(re.search(r"[CС]\W*\d{2}\W*P", line) for line in lines):
        return heat, sheet
    options = set()
    for line in lines:
        if re.search(r"[ .]\d{4}$",line):
            continue
        digits = re.sub(r"[ .]", "", line)
        if not re.fullmatch(r"[0-9]{11,}", digits):
            continue
        for n in (1,2):
            suffix = digits[-(10+n):]
            if len(suffix) == 10+n and suffix[0] in "27":
                options.add(("Z"+suffix[1:6], suffix[-n:]))
    return options.pop() if len(options)==1 else (heat,sheet)


def recover_missing(raw, heat, sheet):
    """Дополнительные варианты только для пустых полей с обязательной проверкой."""
    lines = [line.upper().strip() for line in raw.splitlines()]
    if not heat:
        full = {f"{m[1]}-В{m[2]}" for line in lines if
                (m := re.fullmatch(r"(20\d{2})[.:][BВ8](\d{6})(?: *[123]00)?", line))}
        if len(full) == 1:
            heat = full.pop()
    if sheet:
        return heat, sheet
    if "В" in heat:
        mmk = {m[1]+m[2] for line in lines if
               (m := re.fullmatch(r"(\d{5})[-. ](\d{4})", line))}
        if len(mmk) == 1:
            return heat, mmk.pop()
        return heat, sheet
    options = set()
    for line in lines:
        if ":" not in line:
            continue
        match = re.search(r"([VZ]\d{5})[ .-]?(?:\d{4}[:.]?|\d{2}:\d|\d{3}:)(\d{2})$", line)
        if match and (not heat or heat.endswith(match[1])):
            options.add((heat or match[1], match[2]))
    if len(options) == 1:
        return options.pop()
    if heat or options:
        return heat, sheet
    # Для Z проверяем, не даёт ли сдвиг на один-два знака
    # альтернативный код с коротким листом или без него.
    for line in lines:
        if " " in line:
            continue
        if line.isdigit() and len(line) >= 12 and any(d in "27" for d in line[-11:-9]):
            continue
        match = re.fullmatch(r"\d*([27])(\d{5})[.]?\d{4}[:.]?(\d{2})", line)
        if match and any(sum(c.isdigit() for c in other)>=7 for other in lines if other != line):
            options.add(("Z"+match[2], match[3]))
    return options.pop() if len(options) == 1 else (heat, sheet)
