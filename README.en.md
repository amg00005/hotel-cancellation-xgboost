**English** · [Español](README.md)

<p align="center"><img src="assets/header.svg" alt="Hotel windows going dark" width="100%"></p>

# Hotel cancellation prediction

A model that estimates which bookings will be cancelled in the 30 days before arrival and suggests a gift to keep each guest. Final project for Machine Learning (UAX).

**Author:** Amaia Martín Grande

## How it works

1. `train.py` prepares the bookings, builds features (lead time, price per person and night, weekend...) and trains an XGBoost model.
2. `inference.py` scores every booking. If the risk reaches 0.3, it compares four gifts and picks the most profitable one, if any.
3. `evaluate.py` tests the model on 20% of the bookings, which it has not seen.

| Gift | Condition | Cost |
|---|---|---|
| A. Breakfast | Hotel with restaurant, booking without breakfast | 4 per person and night + 5 |
| B. Room upgrade | Hotel with more than 80 rooms | 9% of the rate + 5 |
| C. Parking | Hotel with parking | 7 per night + 5 |
| D. Spa | Hotel with pool and spa | 9 per person + 5 |

## Results

On the test bookings, with a 0.3 threshold:

| Metric | Value |
|---|---|
| AUC | 0.906 |
| Precision on cancellations | 0.61 |
| Recall on cancellations | 0.71 |

The model catches 7 in 10 cancellations, and 6 in 10 alerts are right. How likely each gift is to work is an assumption given in the assignment, not something measured.

The first version used `reservation_status` as a feature. That column already says whether the booking was cancelled, so it inflated the AUC to 0.998. It is fixed here.

## How to run it

Bookings are in `bookings.csv` and hotels in `hotels.csv`.

```bash
pip install -r requirements.txt
python evaluate.py
python train.py
python inference.py
```

With Docker:

```bash
docker build -t hotel-xgb-model .
docker run -v $(pwd):/app -e SCRIPT_TO_RUN=train hotel-xgb-model
docker run -v $(pwd):/app -e SCRIPT_TO_RUN=inference hotel-xgb-model
```
