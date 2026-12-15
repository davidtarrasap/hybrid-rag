"""Fixed test users and the GICS sectors each one covers."""

SECTORS = frozenset(
    {
        "Communication Services",
        "Consumer Discretionary",
        "Consumer Staples",
        "Financials",
        "Health Care",
        "Industrials",
        "Information Technology",
        "Materials",
        "Utilities",
    }
)

USERS: dict[str, frozenset[str]] = {
    "analyst_tech": frozenset({"Information Technology", "Communication Services"}),
    "analyst_consumer": frozenset({"Consumer Discretionary", "Consumer Staples"}),
    "analyst_health_industrials": frozenset({"Health Care", "Industrials"}),
    "analyst_financials": frozenset({"Financials", "Utilities", "Materials"}),
    "admin": SECTORS,
}
