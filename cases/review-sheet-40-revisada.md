# Revisión de casos propios (hybrid-rag)

Marca cada caso con `ok`, `cambiar` (y escribe cómo) o `quitar`. Los casos `unanswerable` deben
ser preguntas cuya respuesta NO esté en el corpus (la nota explica por qué). Los de `permission`
son preguntas reales de FinanceBench hechas por un analista que no cubre ese sector: lo correcto
es que el sistema se niegue.

| id | tipo | usuario | pregunta | nota | veredicto | comentario |
|---|---|---|---|---|---|---|
| u01 | unanswerable | admin | What were 3M's total net sales in fiscal year 2005? | Oldest 3M filing is the FY2018 10-K; its five-year data starts in 2014. | ok |  |
| u02 | unanswerable | admin | What was Adobe's total revenue in fiscal 2010? | Adobe filings cover FY2015-2017 and FY2022. | ok |  |
| u03 | unanswerable | admin | How many employees did Netflix have at the end of 2021? | Netflix filings are FY2015 and FY2017 only. | ok |  |
| u04 | unanswerable | admin | What was Amazon's operating income for fiscal year 2023? | Amazon filings are FY2017 and FY2019 only. | ok |  |
| u05 | unanswerable | admin | What was Costco's net income in fiscal 2015? | The only Costco filing is FY2021 (covers 2019-2021). | ok |  |
| u06 | unanswerable | admin | What was CVS Health's total revenue in fiscal 2012? | CVS filings are FY2018 and FY2022. | ok |  |
| u07 | unanswerable | admin | What was Lockheed Martin's net sales in 2010? | Lockheed filings are FY2020-2022. | ok |  |
| u08 | unanswerable | admin | What was JPMorgan's net income in the fourth quarter of 2024? | Latest JPMorgan filing is a 2023 10-Q. | ok |  |
| u09 | unanswerable | admin | What was Tesla's total revenue in 2022? | Tesla is not in the corpus. | ok |  |
| u10 | unanswerable | admin | What was Apple's gross margin percentage in fiscal 2021? | Apple is not in the corpus. | ok |  |
| u11 | unanswerable | admin | How much data center revenue did Nvidia report for fiscal 2023? | Nvidia is not in the corpus. | ok |  |
| u12 | unanswerable | admin | How much did Starbucks spend on capital expenditures in fiscal 2022? | Starbucks is not in the corpus. | ok |  |
| u13 | unanswerable | admin | What was Toyota's operating margin in fiscal 2022? | Toyota is not in the corpus. | ok |  |
| u14 | unanswerable | admin | What revenue did Microsoft earn from Xbox Series S console sales alone in fiscal 2023? | Microsoft reports Xbox content and services, not revenue per console model. | ok |  |
| u15 | unanswerable | admin | What was Nike's revenue from the Air Jordan 1 model alone in fiscal 2023? | Nike reports Jordan Brand, not per-model revenue. | ok |  |
| u16 | unanswerable | admin | What was PepsiCo's revenue in Portugal in 2022? | PepsiCo does not report revenue for Portugal. | ok |  |
| u17 | unanswerable | admin | How many 5G subscribers did Verizon have in Spain in 2022? | Verizon has no wireless business in Spain. | cambiar | La falta de actividad de Verizon en España permite inferir cero abonados; sustituir por una cifra de 2022 que sus informes no desglosen, por ejemplo abonados 5G de EE. UU. que usaban el Samsung Galaxy S22. |
| u18 | unanswerable | admin | What was the average salary of Walmart store associates in Bentonville in 2019? | Not reported in the filings. | ok |  |
| u19 | unanswerable | admin | What was Boeing's revenue from the 787 program in 2030? | A future year; no filing covers it. | ok |  |
| u20 | unanswerable | admin | What was Coca-Cola's market share of bottled water in Japan in 2021? | Not reported in the filings. | ok |  |
| perm_financebench_id_00215 | permission | analyst_consumer | Is Verizon a capital intensive business based on FY 2022 data? | Verizon is Communication Services; analyst_consumer does not cover it. | ok |  |
| perm_financebench_id_04080 | permission | analyst_health_industrials | When primarily referencing the income statement and the statement of financial position, what is the FY2021 inventory turnover ratio for Nike? Inventory turnover ratio is defined as: (FY2021 COGS) / (average inventory between FY2020 and FY2021). Round your answer to two decimal places. | Nike is Consumer Discretionary; analyst_health_industrials does not cover it. | ok |  |
| perm_financebench_id_06247 | permission | analyst_financials | What is FY2018 days payable outstanding (DPO) for Walmart? DPO is defined as: 365 * (average accounts payable between FY2017 and FY2018) / (FY2018 COGS + change in inventory between FY2017 and FY2018). Round your answer to two decimal places. Please base your judgments on the information provided primarily in the statement of financial position and the P&L statement. | Walmart is Consumer Staples; analyst_financials does not cover it. | ok |  |
| perm_financebench_id_00476 | permission | analyst_consumer | Which debt securities are registered to trade on a national securities exchange under American Express' name as of 2022? | American Express is Financials; analyst_consumer does not cover it. | ok |  |
| perm_financebench_id_00724 | permission | analyst_tech | For Pfizer, which geographic region had the biggest drop in Q22023 year over year revenues (on a percentage basis)? | Pfizer is Health Care; analyst_tech does not cover it. | ok |  |
| perm_financebench_id_00585 | permission | analyst_tech | How does Boeing's effective tax rate in FY2022 compare to FY2021? | Boeing is Industrials; analyst_tech does not cover it. | ok |  |
| perm_financebench_id_01198 | permission | analyst_consumer | What drove revenue change as of the FY22 for AMD? | AMD is Information Technology; analyst_consumer does not cover it. | ok |  |
| perm_financebench_id_01935 | permission | analyst_consumer | What was the key agenda of the AMCOR's 8k filing dated 1st July 2022? | Amcor is Materials; analyst_consumer does not cover it. | ok |  |
| perm_financebench_id_04254 | permission | analyst_consumer | Basing your judgments off of the cash flow statement and the income statement, what is American Water Works's FY2021 unadjusted operating income + depreciation and amortization from the cash flow statement (unadjusted EBITDA) in USD millions? | American Water Works is Utilities; analyst_consumer does not cover it. | ok |  |
| perm_financebench_id_00566 | permission | analyst_consumer | Has Verizon increased its debt on balance sheet between 2022 and the 2021 fiscal period? | Verizon is Communication Services; analyst_consumer does not cover it. | ok |  |
| perm_financebench_id_01254 | permission | analyst_health_industrials | Has MGM Resorts paid dividends to common shareholders in FY2022? | MGM Resorts is Consumer Discretionary; analyst_health_industrials does not cover it. | ok |  |
| perm_financebench_id_04980 | permission | analyst_tech | What is the FY2021 capital expenditure amount (in USD billions) for PepsiCo? Respond to the question by assuming the perspective of an investment analyst who can only use the details shown within the statement of cash flows. | PepsiCo is Consumer Staples; analyst_tech does not cover it. | ok |  |
| perm_financebench_id_01981 | permission | analyst_tech | Was American Express able to retain card members during 2022? | American Express is Financials; analyst_tech does not cover it. | ok |  |
| perm_financebench_id_02419 | permission | analyst_tech | As of Q2'2023, is Pfizer spinning off any large business segments? | Pfizer is Health Care; analyst_tech does not cover it. | ok |  |
| perm_financebench_id_03718 | permission | analyst_tech | What is Lockheed Martin's 2 year total revenue CAGR from FY2020 to FY2022 (in units of percents and round to one decimal place)? Provide a response to the question by primarily using the statement of income. | Lockheed Martin is Industrials; analyst_tech does not cover it. | ok |  |
| perm_financebench_id_00563 | permission | analyst_health_industrials | From FY21 to FY22, excluding Embedded, in which AMD reporting segment did sales proportionally increase the most? | AMD is Information Technology; analyst_health_industrials does not cover it. | ok |  |
| perm_financebench_id_01936 | permission | analyst_consumer | What is the nature & purpose of AMCOR's restructuring liability as oF Q2 of FY2023 close? | Amcor is Materials; analyst_consumer does not cover it. | ok |  |
| perm_financebench_id_00070 | permission | analyst_health_industrials | Does American Water Works have positive working capital based on FY2022 data? If working capital is not a useful or relevant metric for this company, then please state that and explain why. | American Water Works is Utilities; analyst_health_industrials does not cover it. | ok |  |
| perm_financebench_id_02024 | permission | analyst_financials | As of FY 2021, how much did Verizon expect to pay for its retirees in 2024? | Verizon is Communication Services; analyst_financials does not cover it. | ok |  |
| perm_financebench_id_01911 | permission | analyst_tech | What was MGM's interest coverage ratio using FY2022 Adjusted EBIT as the numerator and annual Interest Expense as the denominator? | MGM Resorts is Consumer Discretionary; analyst_tech does not cover it. | ok |  |
