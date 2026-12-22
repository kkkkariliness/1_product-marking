import re
from typing import Sequence, Tuple

# A heat number is year + letter + digits. OCR often reads the Cyrillic letter В right after the year as 8 or Latin B.
# Длина номера после года задана форматом: у В – 6 цифр, у V/Z – 5.
_HEAT_LETTER = re.compile(r"(20\d{2})([-.\s]?)[8B](?=\d{5,6})")


def fix_heat_letter(line: str) -> str:
    return _HEAT_LETTER.sub(r"\1\2В", line)


def postprocess_lines(lines: Sequence[str]) -> Tuple[str, ...]:
    return tuple(fix_heat_letter(line) for line in lines)

# У ММК после года и В ровно 6 цифр; у V/Z – 5. Границу задаёт длина
# формата, но номер принимается только если после него конец строки,
# разделитель или короткий служебный суффикс с нецифровым символом
# (например, «10C»). Длинный цифровой хвост границей не является.
_HEAT = re.compile(
    r"(?<!\w)(?:(20[0-9]{2})[- \t]?)([ВB][0-9]{6}|[VZ][0-9]{5})"
    r"(?=$|[^\w]|(?=\w{1,3}(?=\W|$))(?!(?:[0-9]{1,3})(?=\W|$)))"
    r"|(?<!\w)([VZ][0-9]{5})(?!\w)"
)
_MMK_SHEET = re.compile(r"(?<!\w)([0-9]{5})[- \t]([0-9]{4})(?!\w)")
# У ММК лист напечатан двумя группами цифр; у V/Z – короткий номер
# после четырёхзначного числа (возможно, отдельной строкой).
# У V/Z перед четырёхзначным числом может стоять служебный префикс
# (например, «n.»), а номер листа иногда попадает в отдельную строку.
_URAL_SHEET = re.compile(r"^[^0-9]*(?:[0-9]{4})[ \t]+([0-9]{1,2})[ \t]*$")


def extract_fields(lines: Sequence[str]) -> Tuple[str, str]:
    candidates = [(line, match) for line in lines for match in _HEAT.finditer(line)]
    heats = {
        f"{match[1]}-{match[2].replace('B', 'В')}" if match[1] else match[3]
        for _, match in candidates
    }
    if len(heats) != 1:
        return "", ""
    heat = next(iter(heats))
    if "В" in heat:
        sheets = {match[1] + match[2] for line in lines for match in _MMK_SHEET.finditer(line)}
    else:
        sheets = {
            sheet[1] for line, match in candidates
            if (sheet := _URAL_SHEET.fullmatch(line[match.end():]))
        }
        # OCR иногда выносит строку с четырёхзначным числом и номером листа
        # отдельно от строки с кодом плавки. Тогда ищем её среди всех строк.
        if not sheets:
            sheets = {
                sheet[1] for line in lines
                if (sheet := _URAL_SHEET.fullmatch(line))
            }
    return heat, next(iter(sheets)) if len(sheets) == 1 else ""
