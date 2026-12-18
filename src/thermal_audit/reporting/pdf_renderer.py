import re
from dataclasses import replace
from io import BytesIO
from pathlib import Path

from fpdf import FPDF

from thermal_audit.domain.models import AnalysisResult


def _font_paths():
    candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ]
    return next(((regular, bold) for regular, bold in candidates if Path(regular).exists()), None)


def _plain(text: str) -> str:
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    return re.sub(r"[*`_]", "", text).strip()


def _wrap(text: str, pdf: FPDF, width: float) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        if pdf.get_string_width(word) > width:
            if current:
                lines.append(current)
                current = ""
            chunk = ""
            for character in word:
                if chunk and pdf.get_string_width(chunk + character) > width:
                    lines.append(chunk)
                    chunk = character
                else:
                    chunk += character
            current = chunk
            continue
        candidate = f"{current} {word}".strip()
        if current and pdf.get_string_width(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current or not lines:
        lines.append(current)
    return lines


class PdfRenderer:
    def render_batch(self, markdown: str, results: list[AnalysisResult], model_used: str) -> bytes:
        from PIL import Image, ImageDraw

        tiles = []
        for result in results:
            image = Image.open(BytesIO(result.panel_png_bytes)).convert("RGB")
            image.thumbnail((760, 300))
            tile = Image.new("RGB", (780, 340), "white")
            tile.paste(image, ((780 - image.width) // 2, 28))
            ImageDraw.Draw(tile).text((12, 8), f"Sample {len(tiles) + 1}", fill=(25, 35, 45))
            tiles.append(tile)
        contact = Image.new("RGB", (1560, max(340, ((len(tiles) + 1) // 2) * 340)), "white")
        for index, tile in enumerate(tiles):
            contact.paste(tile, ((index % 2) * 780, (index // 2) * 340))
        stream = BytesIO()
        contact.save(stream, format="PNG")
        cover = replace(results[0], sample_id=f"Пакет кадрів: {len(results)}", panel_png_bytes=stream.getvalue())
        return self.render(markdown, cover, model_used)

    def render(self, markdown: str, result: AnalysisResult, model_used: str) -> bytes:
        fonts = _font_paths()

        class AuditPDF(FPDF):
            def header(self):
                if self.page_no() > 1:
                    self.set_y(9)
                    self.set_font(family, "B", 8)
                    self.set_text_color(70, 82, 94)
                    self.cell(0, 5, "ЗВІТ ЗА РЕЗУЛЬТАТАМИ ОБСТЕЖЕННЯ RGB + IR", align="L")
                    self.set_draw_color(170, 180, 188)
                    self.line(self.l_margin, 16, self.w - self.r_margin, 16)
                    self.set_y(21)

            def footer(self):
                self.set_y(-12)
                self.set_draw_color(170, 180, 188)
                self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
                self.set_y(-10)
                self.set_font(family, "", 8)
                self.set_text_color(90, 98, 105)
                self.cell(0, 6, f"Зразок: {result.sample_id}    |    Сторінка {self.page_no()}/{{nb}}", align="R")

        pdf = AuditPDF()
        pdf.set_auto_page_break(auto=True, margin=16)
        pdf.alias_nb_pages()
        if fonts:
            regular, bold = fonts
            pdf.add_font("Audit", "", regular)
            pdf.add_font("Audit", "B", bold if Path(bold).exists() else regular)
            family = "Audit"
        else:
            family = "Helvetica"

        def write_full(text: str, height: float, **kwargs):
            # A full-width multi_cell with new_x=RIGHT leaves x at the right
            # margin. Reset both coordinates for the next paragraph.
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, height, text, new_x="LMARGIN", new_y="NEXT", **kwargs)

        pdf.add_page()
        pdf.set_text_color(30, 39, 48)
        pdf.set_font(family, "B", 15)
        write_full("ЗВІТ ЗА РЕЗУЛЬТАТАМИ\nТЕРМОВІЗІЙНОГО ТА ВІЗУАЛЬНОГО ОБСТЕЖЕННЯ (RGB + IR)", 8, align="C")
        pdf.ln(4)
        pdf.set_font(family, "B", 10)
        pdf.cell(0, 6, f"Ідентифікатор зразка: {result.sample_id}", ln=1)
        pdf.set_font(family, "", 9)
        pdf.cell(0, 5, f"Дата аналізу (UTC): {result.generated_at_utc}", ln=1)
        pdf.cell(0, 5, "Об'єкт / адреса: не надано", ln=1)
        pdf.cell(0, 5, f"Категорія технічного стану: {result.quant_metrics.condition_category}", ln=1)
        pdf.ln(4)
        pdf.set_font(family, "", 9)
        write_full("Метою аналізу є виявлення локальних відхилень на наданій парі RGB та IR зображень. Звіт містить результати автоматизованого аналізу; він не замінює натурне обстеження та інструментальні вимірювання.", 5)
        pdf.ln(3)
        pdf.set_font(family, "B", 10)
        pdf.cell(0, 6, "Матеріали обстеження", ln=1)
        pdf.set_font(family, "", 8)
        write_full("Вихідні кадри та карти виявлених зон. IR-показники сервісу нормовані й не відображають температуру в °C.", 4.5)
        pdf.image(BytesIO(result.panel_png_bytes), x=pdf.l_margin, w=pdf.w - pdf.l_margin - pdf.r_margin)
        pdf.ln(3)
        pdf.set_font(family, "", 8)
        write_full(f"Аналітика звіту: {model_used}", 4.5)

        # Render the model/fallback analysis as a formal report body.
        lines = markdown.splitlines()
        in_table = False
        table_rows: list[list[str]] = []

        def flush_table():
            nonlocal table_rows
            if not table_rows:
                return
            column_count = max(len(row) for row in table_rows)
            usable = pdf.w - pdf.l_margin - pdf.r_margin
            if column_count == 3:
                widths = [62, 36, usable - 98]
            elif column_count == 7:
                widths = [usable * fraction for fraction in (.13, .09, .06, .11, .12, .22, .27)]
            else:
                widths = [usable / column_count] * column_count
            line_height = 4.3
            for row_index, row in enumerate(table_rows):
                style = "B" if row_index == 0 else ""
                pdf.set_font(family, style, 8)
                cells = []
                for index, width in enumerate(widths):
                    content = row[index] if index < len(row) else ""
                    pdf.set_font(family, "B" if row_index == 0 else "", 8)
                    cells.append(_wrap(_plain(content), pdf, width - 2))
                row_height = max(map(len, cells)) * line_height + 2
                if pdf.get_y() + row_height > pdf.page_break_trigger:
                    pdf.add_page()
                x, y = pdf.l_margin, pdf.get_y()
                for index, cell_lines in enumerate(cells):
                    pdf.set_xy(x, y)
                    pdf.multi_cell(widths[index], line_height, "\n".join(cell_lines), border=1, new_x="RIGHT", new_y="TOP", max_line_height=line_height)
                    x += widths[index]
                pdf.set_xy(pdf.l_margin, y + row_height)
            pdf.ln(2)
            table_rows = []

        for raw in lines:
            line = raw.strip()
            if line.startswith("|"):
                in_table = True
                row = [part.strip() for part in line.strip("|").split("|")]
                if row and all(set(cell) <= {"-", ":"} for cell in row):
                    continue
                table_rows.append(row)
                continue
            if in_table:
                flush_table()
                in_table = False
            if not line or line.startswith("# "):
                continue
            if line.startswith(("**Ідентифікатор зразка:**", "**Дата аналізу", "**Об'єкт / адреса:**", "**Категорія технічного стану:**")):
                continue
            if line.startswith(">"):
                pdf.set_font(family, "", 8)
                pdf.set_text_color(90, 98, 105)
                write_full(_plain(line.lstrip("> ")), 4.5)
                pdf.set_text_color(30, 39, 48)
                continue
            if line.startswith("## "):
                pdf.ln(3)
                pdf.set_font(family, "B", 11)
                pdf.set_text_color(34, 63, 83)
                write_full(_plain(line[3:]), 6)
                pdf.set_text_color(30, 39, 48)
                continue
            if line.startswith("**") and line.endswith("**"):
                pdf.set_font(family, "B", 9)
                write_full(_plain(line), 5)
                continue
            pdf.set_font(family, "", 9)
            line = re.sub(r"^[-*]\s+", "•  ", line)
            line = re.sub(r"^\d+\.\s+", "•  ", line)
            write_full(_plain(line), 5)
        flush_table()

        if pdf.get_y() > pdf.page_break_trigger - 30:
            pdf.add_page()
        pdf.ln(6)
        pdf.set_draw_color(110, 120, 128)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(5)
        pdf.set_font(family, "", 9)
        pdf.cell(0, 5, "Технічний спеціаліст  ______________________________", ln=1)
        pdf.set_x(pdf.w - 76)
        pdf.cell(34, 5, "Дата __________")
        pdf.cell(34, 5, "Підпис __________")

        output = pdf.output()
        return bytes(output) if isinstance(output, (bytes, bytearray)) else output.encode("latin1")
