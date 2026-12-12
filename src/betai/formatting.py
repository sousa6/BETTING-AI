"""Formatos portugueses dos números das mensagens (percentagens, euros, odds), partilhados pelos relatórios."""

from __future__ import annotations


def pct(value: float, digits: int = 1) -> str:
    """Percentagem em formato português ("2,5%")."""
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def eur(value: float) -> str:
    """Euros em formato português ("2,50 €")."""
    return f"{value:.2f} €".replace(".", ",")


def odds(value: float) -> str:
    """Odd com vírgula ("2,50")."""
    return f"{value:.2f}".replace(".", ",")


def sign(value: float) -> str:
    """Sinal de um resultado: "+" (positivo ou zero) ou "−" (negativo); o número vai depois, sem sinal."""
    return "−" if value < 0 else "+"
