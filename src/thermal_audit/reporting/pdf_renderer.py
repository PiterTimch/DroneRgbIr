import re
from io import BytesIO
from pathlib import Path

from fpdf import FPDF

from thermal_audit.domain.models import AnalysisResult


def _font_paths():
    candidates=[("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),("C:/Windows/Fonts/arial.ttf","C:/Windows/Fonts/arialbd.ttf")]
    return next(((a,b) for a,b in candidates if Path(a).exists()),None)


class PdfRenderer:
    def render(self,markdown:str,result:AnalysisResult,model_used:str)->bytes:
        pdf=FPDF(); pdf.set_auto_page_break(True,margin=14); pdf.add_page()
        fonts=_font_paths()
        if fonts: pdf.add_font("Audit","",fonts[0]); pdf.add_font("Audit","B",fonts[1] if Path(fonts[1]).exists() else fonts[0]); family="Audit"
        else: family="Helvetica"
        pdf.set_font(family,"B",12); pdf.multi_cell(0,7,"Технічний аудит RGB + IR")
        pdf.set_font(family,"",9); pdf.multi_cell(0,5,f"Зразок: {result.sample_id} | Аналітика: {model_used}")
        pdf.image(BytesIO(result.panel_png_bytes),w=190); pdf.ln(4)
        table=[]
        def flush():
            nonlocal table
            if not table:return
            rows=[r for r in table if not all(set(c.strip()) <= {"-",":"} for c in r)]
            for i,row in enumerate(rows):
                pdf.set_font(family,"B" if i==0 else "",8)
                for cell in row: pdf.multi_cell(0,4.5,re.sub(r"[*`_]","",cell),new_x="LMARGIN",new_y="NEXT")
            table=[]
        for raw in markdown.splitlines():
            line=raw.strip()
            if line.startswith("|"): table.append([x.strip() for x in line.strip("|").split("|")]); continue
            flush()
            if not line: pdf.ln(2); continue
            if line.startswith("#"): pdf.set_font(family,"B",11)
            elif line.startswith(("- ","* ")): line="• "+line[2:]; pdf.set_font(family,"",9)
            else: pdf.set_font(family,"",9)
            pdf.multi_cell(0,5,re.sub(r"[*`]","",line.lstrip("# ")))
        flush(); data=pdf.output(); return bytes(data) if isinstance(data,(bytes,bytearray)) else data.encode("latin1")
