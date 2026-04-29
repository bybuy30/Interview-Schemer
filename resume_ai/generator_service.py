import os
from datetime import datetime

from fpdf import FPDF


class GeneratorService:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _safe_name(self, raw_name: str) -> str:
        return "".join(char for char in raw_name if char.isalnum() or char in ("_", "-")) or "resume"

    def _render_pdf(self, resume_data: dict, file_path: str) -> str:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=10)
        pdf.set_font("Arial", "B", 16)
        name = resume_data.get("personal_info", {}).get("full_name", "Professional Resume")
        pdf.cell(0, 10, name, ln=True)
        pdf.set_font("Arial", "", 11)

        for section in ("skills", "projects", "education", "experience", "languages", "hobbies"):
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 8, section.capitalize(), ln=True)
            pdf.set_font("Arial", "", 11)
            items = resume_data.get(section, [])
            if section in {"skills", "languages", "hobbies"}:
                pdf.multi_cell(0, 7, ", ".join(items) if items else "N/A")
            else:
                for item in items:
                    pdf.multi_cell(0, 7, f"- {item.get('details', '')}")
            pdf.ln(2)

        pdf.output(file_path)
        return file_path

    def _render_latex(self, resume_data: dict, file_path: str) -> str:
        name = resume_data.get("personal_info", {}).get("full_name", "Professional Resume")
        tex = [
            "\\documentclass[11pt]{article}",
            "\\usepackage[margin=0.8in]{geometry}",
            "\\begin{document}",
            f"\\section*{{{name}}}",
        ]
        for section in ("skills", "projects", "education", "experience", "languages", "hobbies"):
            tex.append(f"\\subsection*{{{section.capitalize()}}}")
            if section in {"skills", "languages", "hobbies"}:
                tex.append(", ".join(resume_data.get(section, [])) or "N/A")
            else:
                tex.append("\\begin{itemize}")
                for item in resume_data.get(section, []):
                    tex.append(f"\\item {item.get('details', '')}")
                tex.append("\\end{itemize}")
        tex.append("\\end{document}")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write("\n".join(tex))
        return file_path

    def generate(self, resume_data: dict, output_format: str = "pdf") -> str:
        filename_base = self._safe_name(resume_data.get("personal_info", {}).get("full_name", "resume"))
        timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        if output_format.lower() == "latex":
            path = os.path.join(self.output_dir, f"{filename_base}_{timestamp}.tex")
            return self._render_latex(resume_data, path)
        path = os.path.join(self.output_dir, f"{filename_base}_{timestamp}.pdf")
        return self._render_pdf(resume_data, path)
