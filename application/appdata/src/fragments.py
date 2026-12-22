"""Последний этап разбора строк для экрана оператора и повторной оценки."""
import re


def fragment_fields(raw, heat, sheet):
    """Дополнить только пустые поля. Не выводить год из служебных цифр."""
    if (heat and sheet) or "В" in heat:
        return heat, sheet
    lines = [t.upper().strip() for t in raw.splitlines()]
    if not heat:
        # Для обрезанного суффикса ММК дополнительно требуем структуру листа 5+4.
        full = {m[1] + "-В" + m[2] for t in lines if
                (m := re.fullmatch(r"(20\d{2})[-. ][BВ8](\d{6}) *(?:00|[123]0\d?)", t))}
        sheets = {m[1] + m[2] for t in lines if
                  (m := re.fullmatch(r"(\d{5})[-. ](\d{4})", t))}
        if full:
            if len(full) == 1 and len(sheets) == 1 and (not sheet or sheet in sheets):
                return full.pop(), sheets.pop()
            return heat, sheet
    if sheet:
        return heat, sheet

    candidates = set()
    for t in lines:
        # Разделитель, который не принял основной разбор.
        m = re.search(r"([VZ]\d{5})[ .:-]?\d{4}[ .:'-]?(\d{1,2})$", t)
        if m and (not heat or heat.endswith(m[1])):
            candidates.add((heat or m[1], m[2]))
    if not candidates and not heat and not re.search(r"[VZВB]\d{4}", raw.upper()):
        for t in lines:
            # Отсечь похожие строки габаритов и одиночную группу без контекста.
            if not re.fullmatch(r"[0-9 .:-]+", t) or re.search(r"1[12]\d{2}0$", t):
                continue
            if not any(len(re.findall(r"\d", other)) >= 6 for other in lines if other != t):
                continue
            # 7 вместо точечной Z допускаем только после префикса. При одной
            # цифре листа возможна обрезка, при 70 неоднозначна сама буква.
            if re.fullmatch(r"7\d{11}", t):
                continue
            for m in re.finditer(r"(?<=\d)(?=7([1-9]\d{4})[ .:-]?\d{4}(?:[ .:-]?(\d{2}))?$)", t):
                candidates.add(("Z" + m[1], m[2] or ""))
    if len(candidates) != 1:
        return heat, sheet
    code, number = candidates.pop()
    if any(re.fullmatch(r"\d{1,2}", t) and t != number for t in lines):
        number = ""
    return code, number
