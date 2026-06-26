"""
Service de génération de rapports PDF.
Extrait de app.py pour modularité.
"""
import tempfile
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from typing import Optional


def generate_pdf_report(
    tweet: str,
    analyse: str,
    strategie: str,
    messages: str,
    titre_personnalise: Optional[str] = None
) -> str:
    """
    Génère un rapport PDF complet de l'analyse de crise.

    Args:
        tweet: Texte original du tweet analysé
        analyse: Résultat de l'analyse (Agent 1)
        strategie: Stratégie de réponse (Agent 2)
        messages: Messages rédigés (Agent 3)
        titre_personnalise: Titre optionnel pour le rapport

    Returns:
        Chemin du fichier PDF généré
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
        pdf_path = tmp.name

    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    # Titre
    titre = titre_personnalise or "Rapport d'Analyse de Crise - CNC"
    story.append(Paragraph(titre, styles['Title']))
    story.append(Spacer(1, 0.2 * inch))

    # Tweet original
    story.append(Paragraph("<b>Tweet analysé :</b>", styles['Heading2']))
    story.append(Paragraph(tweet, styles['Normal']))
    story.append(Spacer(1, 0.2 * inch))

    # Analyse
    story.append(Paragraph("<b>🔍 Analyse</b>", styles['Heading2']))
    for line in analyse.split('\n'):
        if line.strip():
            story.append(Paragraph(line, styles['Normal']))
    story.append(Spacer(1, 0.2 * inch))

    # Stratégie
    story.append(Paragraph("<b>🎯 Stratégie de réponse</b>", styles['Heading2']))
    for line in strategie.split('\n'):
        if line.strip():
            story.append(Paragraph(line, styles['Normal']))
    story.append(Spacer(1, 0.2 * inch))

    # Messages
    story.append(Paragraph("<b>✍️ Messages de réponse</b>", styles['Heading2']))
    for line in messages.split('\n'):
        if line.strip():
            story.append(Paragraph(line, styles['Normal']))

    doc.build(story)
    return pdf_path