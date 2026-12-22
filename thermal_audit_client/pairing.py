from pathlib import PurePath


def pair_by_name(rgb_names: list[str], ir_names: list[str]) -> list[tuple[str, str]]:
    if not rgb_names or not ir_names:
        raise ValueError("Додайте RGB та IR зображення.")

    def index(names: list[str], kind: str) -> dict[str, str]:
        result = {}
        for name in names:
            sample = PurePath(name.replace("\\", "/")).stem.strip().casefold()
            if not sample:
                raise ValueError(f"Некоректне ім’я {kind} файлу.")
            if sample in result:
                raise ValueError(f"Повторюється ім’я {kind} кадру: {sample}.")
            result[sample] = name
        return result

    rgb, ir = index(rgb_names, "RGB"), index(ir_names, "IR")
    if rgb.keys() != ir.keys():
        missing_ir = sorted(rgb.keys() - ir.keys())
        missing_rgb = sorted(ir.keys() - rgb.keys())
        details = []
        if missing_ir:
            details.append("немає IR для: " + ", ".join(missing_ir))
        if missing_rgb:
            details.append("немає RGB для: " + ", ".join(missing_rgb))
        raise ValueError("Не вдалося скласти пари за іменами файлів (" + "; ".join(details) + ").")
    return [(rgb[key], ir[key]) for key in sorted(rgb)]
