# Bug Fix Record

| Bug number | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---:|---|---|---|---|---|
| 1 | `encode_labels()` | Mixed case and surrounding spaces raise `KeyError`. | Raw values are used as dictionary keys. | Strip whitespace and lowercase before lookup. | Added tests for `Yes`, ` no `, `YES`, `No`, and an invalid value. |
| 2 | `split_and_scale()` | Test rows influence scaler statistics. | Scaler is fitted on all rows before splitting. | Split first; fit scaler on `X_train` only. | Compared scaler mean with the transformed training split and official check. |
| 3 | `apply_threshold()` | Probability equal to threshold is classified as 0. | Uses `>` instead of `>=`. | Use `>=` as required. | Tested probabilities below, equal to, and above 0.5. |
| 4 | `confusion_counts()` | False positives and false negatives are swapped. | The actual=1, predicted=0 branch increments `fp`. | Increment `fn` in that branch; keep the final branch for `fp`. | Used the PDF's eight-label example and expected `(3, 1, 2, 2)`. |
| 5 | `precision_recall()` | Division by zero when no positive predictions or actual positives exist. | Denominators are not checked. | Return 0.0 when the corresponding denominator is zero. | Tested a case with no predicted positives. |
| 6 | `f1()` | Returns arithmetic mean instead of F1 harmonic mean. | Formula uses `(precision + recall) / 2`. | Use `2 * P * R / (P + R)` and preserve zero case. | Tested the official expected values. |
