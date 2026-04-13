# Anti-Fraud Analysis Project

## Overview
This project analyzes `transactional-sample.csv` to identify suspicious behavior, propose fraud detection rules, and provide a FastAPI prototype for transaction risk scoring.

## Files
- `transactional-sample.csv`: dataset with transactions and chargeback labels.
- `analysis.py`: exploratory analysis, suspicious behavior detection, and chart generation.
- `anti_fraud_api.py`: FastAPI anti-fraud prototype with a transaction scoring endpoint.
- `requirements.txt`: required Python packages.

## Key Findings
- Chargeback rate is approximately `12.2%`.
- High-risk merchants and users are visible: some merchants have 100% chargeback rates on multiple transactions.
- Some cards show repeated chargebacks and rapid reuse within short time windows.
- `device_id` diversity is also suspicious: a few devices are associated with many distinct cards.
- Large transactions (`>= 2000`) have a higher chargeback rate (`~33.6%`).

## Suspicious Behaviors Identified
- repeated chargebacks from the same `user_id`, `card_number`, and `merchant_id` combinations
- rapid card reuse (3+ transactions within 5 minutes)
- high transaction amount and high velocity patterns
- devices linked to many cards
- merchants with very high chargeback concentration

## Broader Data to Include for Better Fraud Detection
- transaction IP address and geolocation
- billing/shipping address mismatches
- customer authentication events
- device fingerprint and browser metadata
- customer account age and payment history
- merchant category and item details
- prior fraud or dispute history from external sources

## Recommendations
- implement risk scoring using behavioral signals: frequency, amount, card/device reuse, and history
- build feedback loops from chargebacks and disputes into the scoring model
- require stronger authentication for high-risk transactions
- block or challenge transactions from known bad cards/devices/users
- monitor merchant chargeback rates and apply dynamic thresholds

## Solution Design
The prototype API evaluates each transaction by computing a risk score from:
- prior chargeback feedback
- user card diversity
- device card diversity
- 24h spending amount
- short-window transaction velocity
- very high amount thresholds

Transactions with score >= 60 are recommended to `deny`.

## How to Run
1. Install dependencies:
```bash
python -m pip install -r requirements.txt
```
2. Run analysis:
```bash
python analysis.py
```
3. Run the API:
```bash
python anti_fraud_api.py
```
4. Test the API endpoint:
```bash
curl -X POST http://127.0.0.1:8000/antifraud/evaluate \
  -H 'Content-Type: application/json' \
  -d '{"transaction_id":1,"merchant_id":123,"user_id":456,"card_number":"400000******0001","transaction_date":"2019-12-01T12:00:00","transaction_amount":1500.0,"device_id":111111}'
```

## Output
- analysis charts will be saved in the `output` directory.
- the API serves the `/antifraud/evaluate` endpoint for real-time scoring.
