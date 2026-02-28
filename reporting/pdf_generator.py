# reporting/pdf_generator.py
"""
PDF Report Generation
"""
from datetime import datetime, date
from typing import Dict, List, Optional
import io
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, ListFlowable, ListItem
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import matplotlib.pyplot as plt

from reporting.visualizations import CCRVisualizer


class CCRReportGenerator:
    """
    Generate PDF reports for CCR risk pack
    """

    def __init__(self, output_dir: str = "./reports"):
        self.output_dir = output_dir
        self.visualizer = CCRVisualizer()
        self.styles = getSampleStyleSheet()

        # Custom styles
        self.styles.add(ParagraphStyle(
            name='ReportTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER
        ))

        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceAfter=12,
            spaceBefore=20,
            textColor=colors.HexColor('#2C3E50')
        ))

        self.styles.add(ParagraphStyle(
            name='BreachCritical',
            parent=self.styles['Normal'],
            textColor=colors.HexColor('#C0392B'),
            fontSize=11,
            fontName='Helvetica-Bold'
        ))

        os.makedirs(output_dir, exist_ok=True)

    def _fig_to_image(self, fig: plt.Figure, width: float = 6*inch) -> Image:
        """Convert matplotlib figure to reportlab Image"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close(fig)

        img = Image(buf, width=width)
        return img

    def _create_table(self, df, col_widths: List[float] = None) -> Table:
        """Create a styled table from DataFrame"""
        data = [df.columns.tolist()] + df.values.tolist()

        table = Table(data, colWidths=col_widths)

        # Style
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498DB')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ECF0F1')),
            ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#ECF0F1'), colors.white])
        ])

        table.setStyle(style)
        return table

    def generate_daily_report(self,
                              exposures: Dict,
                              utilizations,
                              breaches: List,
                              remediation_plans: List,
                              valuation_date: date,
                              report_name: str = None) -> str:
        """
        Generate daily CCR risk pack PDF
        """
        if report_name is None:
            report_name = f"CCR_Risk_Pack_{valuation_date.strftime('%Y%m%d')}.pdf"

        filepath = os.path.join(self.output_dir, report_name)

        doc = SimpleDocTemplate(
            filepath,
            pagesize=letter,
            rightMargin=0.5*inch,
            leftMargin=0.5*inch,
            topMargin=0.5*inch,
            bottomMargin=0.5*inch
        )

        story = []

        # Title page
        story.append(Paragraph("Counterparty Credit Risk", self.styles['ReportTitle']))
        story.append(Paragraph("Daily Risk Pack", self.styles['ReportTitle']))
        story.append(Spacer(1, 20))
        story.append(Paragraph(
            f"Valuation Date: {valuation_date.strftime('%B %d, %Y')}",
            self.styles['Normal']
        ))
        story.append(Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            self.styles['Normal']
        ))
        story.append(PageBreak())

        # Executive Summary
        story.append(Paragraph("Executive Summary", self.styles['SectionHeader']))

        total_notional = sum(e.gross_notional for e in exposures.values())
        max_total_pfe = sum(e.total_post_collateral.max_pfe for e in exposures.values())
        total_epe = sum(e.total_post_collateral.expected_positive_exposure for e in exposures.values())

        summary_data = {
            'Metric': ['Total Counterparties', 'Gross Notional', 'Total Max PFE', 'Total EPE',
                       'Active Breaches', 'Open Remediation Plans'],
            'Value': [
                str(len(exposures)),
                f"${total_notional/1e9:.2f}B",
                f"${max_total_pfe/1e6:.1f}M",
                f"${total_epe/1e6:.1f}M",
                str(len(breaches)),
                str(len(remediation_plans))
            ]
        }

        import pandas as pd
        summary_df = pd.DataFrame(summary_data)
        story.append(self._create_table(summary_df))
        story.append(Spacer(1, 20))

        # Breach alerts
        if breaches:
            story.append(Paragraph("Active Limit Breaches", self.styles['SectionHeader']))
            for breach in breaches:
                severity_style = 'BreachCritical' if breach.severity.value in ['CRITICAL', 'BREACH'] else 'Normal'
                story.append(Paragraph(
                    f"[{breach.severity.value}] {breach.entity_name} - {breach.limit_type}: "
                    f"${breach.breach_amount:,.0f} over limit ({breach.breach_pct*100:.1f}% utilized)",
                    self.styles[severity_style]
                ))
            story.append(Spacer(1, 20))

        # Limit utilization chart
        story.append(Paragraph("Limit Utilization", self.styles['SectionHeader']))
        util_df = utilizations if hasattr(utilizations, 'columns') else pd.DataFrame(utilizations)
        if not util_df.empty and 'Utilization %' in util_df.columns:
            fig = self.visualizer.plot_limit_utilization(util_df)
            story.append(self._fig_to_image(fig, width=7*inch))
        story.append(PageBreak())

        # Counterparty exposure details
        story.append(Paragraph("Counterparty Exposure Profiles", self.styles['SectionHeader']))
        for cp_id, cp_exposure in exposures.items():
            story.append(Paragraph(f"Counterparty: {cp_id}", self.styles['Heading3']))

            fig = self.visualizer.plot_pre_vs_post_collateral(
                cp_exposure.total_pre_collateral,
                cp_exposure.total_post_collateral,
                title=f"{cp_id} - Pre vs Post Collateral Exposure"
            )
            story.append(self._fig_to_image(fig, width=7*inch))
            story.append(Spacer(1, 10))

        # Build and save PDF
        doc.build(story)
        return filepath
