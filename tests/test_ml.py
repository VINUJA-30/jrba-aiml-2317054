import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

# ---- additional tests below ----
# AI-assisted (ChatGPT), checked by me: added tests cover edge cases and regressions.


def test_encode_labels_normalizes_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_rejects_unknown_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_fits_only_training_rows():
    from sklearn.model_selection import train_test_split
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    raw_train, raw_test, _, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)
    assert len(a) == 30 and len(b) == 10 and sum(d) == 3
    expected = [sum(row[j] for row in raw_train) / len(raw_train) for j in range(2)]
    assert list(scaler.mean_.round(6)) == [round(v, 6) for v in expected]


def test_threshold_boundary_values():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]


def test_confusion_counts_uses_false_positive_and_negative_order():
    actual = [1, 0, 1, 1, 0, 0, 1, 0]
    predicted = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(actual, predicted) == (3, 1, 2, 2)


def test_precision_recall_zero_denominators():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)


def test_f1_is_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


def test_cleaning_does_not_mutate_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy(deep=True)
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_cleaning_column_order(customers):
    assert list(customers.columns) == prep.COLUMNS


def test_missing_speed_count(customers):
    assert customers["avg_speed_mbps"].isna().sum() == 31


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_split_sizes_and_stratification(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert len(X_train) == 450 and len(X_test) == 150
    assert int(y_test.sum()) == 40


def test_feature_list_excludes_identifiers_and_leakage():
    assert "customer_id" not in train.FEATURES
    assert "area_type" not in train.FEATURES
    assert "final_bill_raised" not in train.FEATURES


def test_group_report_sorted_and_handles_no_churners():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A", "recall"] == 0.0
    assert report.loc["B", "recall"] == 0.667


def test_evaluate_confusion_matrix_shape(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    pipe = train.build_pipeline(train.LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    result = train.evaluate(pipe, X_test, y_test)
    assert len(result["confusion"]) == 2 and len(result["confusion"][0]) == 2


def test_ticket_model_metrics_and_test_size():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    assert len(X_test) == 60 and metrics["accuracy"] == 0.967


def test_top_words_rejects_unknown_category():
    df = pd.read_csv("data/tickets.csv")
    model, _, _, _ = tickets.train_and_evaluate(df)
    with pytest.raises(ValueError):
        tickets.top_words(model, "unknown")


def test_missing_ticket_text_is_safe():
    assert tickets.clean_text(None) == ""


def test_ticket_prediction_returns_valid_category():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])
    category, probability = tickets.predict_ticket(model, "Net not working since morning")
    assert category == "no_connection" and 0 <= probability <= 1


def test_ticket_cli_usage_message(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert 'Usage: python tickets.py' in captured.err


def test_tanglish_ticket_prediction():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"].fillna(""), df["category"])
    category, probability = tickets.predict_ticket(model, "net varala since morning")
    assert category == "no_connection" and probability >= 0.5


def test_tamil_script_ticket_goes_to_human():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"].fillna(""), df["category"])
    category, probability = tickets.predict_ticket(model, "இணையம் வேலை செய்யவில்லை")
    assert category == "needs_human" and probability < 0.5


def test_short_ticket_goes_to_human():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"].fillna(""), df["category"])
    category, probability = tickets.predict_ticket(model, "hello")
    assert category == "needs_human" and probability < 0.5
