## ELK Lab – What Was Implemented

This README summarizes what was done in this ELK lab, how it was customized beyond the starter repo, and what is currently working end‑to‑end.

---

## 1. Overall Goal

Set up a full **ELK pipeline (Elasticsearch, Logstash, Kibana)** to collect and visualize logs produced during training of a **Logistic Regression classifier** in Python.

---

## 2. Model & Logging (Python)

- **Model**
  - Uses `LogisticRegression` from `scikit-learn` on the **Wine** dataset (`load_wine()`), not Iris.
  - Train/test split with stratification and a higher `max_iter` to ensure convergence.

- **Logging setup**
  - All training logs are written to `training.log` in the project root:

    ```python
    logging.basicConfig(
        filename="training.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    ```

  - The script logs:
    - Start of training on the Wine dataset.
    - Number of training and testing samples.
    - Number of features and target class names.
    - Model accuracy on test data.
    - Weighted F1 score.
    - Per‑class confusion‑matrix components (TP, FP, TN, FN).
    - Global false‑positive and false‑negative rates (averaged across classes).
    - Model coefficients and intercept.

**Result:** Running `python train_model.py` generates rich, line‑based logs in `training.log` that describe both the dataset and model performance.

---

## 3. Logstash Configuration

- **Input (`logstash.conf`)**

  ```plaintext
  input {
    file {
      path => "/Users/ayushmankhandelwal/Desktop/Coursework/MLOps/Lab2_ELK_Setup_Mac/training.log"
      start_position => "beginning"
      sincedb_path => "/dev/null"
      codec => "plain"
    }
  }
  ```

  - Reads directly from the local `training.log`.
  - Uses `codec => "plain"` to match the text format produced by Python logging.

- **Filter**

  ```plaintext
  filter {
    grok {
      match => { "message" => "%{TIMESTAMP_ISO8601:timestamp} - %{LOGLEVEL:loglevel} - %{GREEDYDATA:message}" }
    }
    grok {
      match => { "message" => "F1 Score: %{NUMBER:f1_score}" }
      overwrite => [ "f1_score" ]
    }
    grok {
      match => { "message" => "False Positive Rate: %{NUMBER:fpr}" }
      overwrite => [ "fpr" ]
    }
    grok {
      match => { "message" => "False Negative Rate: %{NUMBER:fnr}" }
      overwrite => [ "fnr" ]
    }
    mutate {
      rename => {
        "timestamp" => "log_timestamp"
        "loglevel"  => "log_level"
        "message"   => "log_message"
      }
    }
  }
  ```

  - First `grok` parses the standard log prefix into `log_timestamp`, `log_level`, and `log_message`.
  - Additional `grok` patterns extract numeric metrics into dedicated fields:
    - `f1_score`
    - `fpr` (false‑positive rate)
    - `fnr` (false‑negative rate)

- **Output**

  ```plaintext
  output {
    elasticsearch {
      hosts => ["localhost:9200"]
      index => "logstash-training"
    }
    stdout {
      codec => rubydebug {
        metadata => false
      }
    }
  }
  ```

  - Sends structured events to Elasticsearch index **`logstash-training`**.
  - Also prints parsed events to stdout for debugging.

**Result:** Logstash tails `training.log`, parses both general log info and key metrics, and writes them into `logstash-training` with fields such as `log_timestamp`, `log_level`, `log_message`, `f1_score`, `fpr`, and `fnr`.

---

## 4. Elasticsearch & Kibana Status

- **Elasticsearch**
  - Running locally with security disabled for simplicity:
    - `xpack.ml.enabled: false`
    - `xpack.security.enabled: false`
    - `xpack.security.enrollment.enabled: false`
  - Index **`logstash-training`** exists and shows documents created by Logstash.

- **Kibana**
  - A **data view** for `logstash-training*` is created with `@timestamp` as the time field.
  - In **Discover**, documents from `logstash-training` are visible and can be filtered by:
    - `log_message` (e.g., “Starting model training on Wine dataset…”, “F1 Score”).
    - Numeric fields `f1_score`, `fpr`, and `fnr`.

**Result:** End‑to‑end pipeline is verified:
- `train_model.py` → `training.log` → Logstash (`logstash.conf`) → Elasticsearch (`logstash-training`) → Kibana Discover (data view on `logstash-training`).

---

## 5. How This Differs from the Starter Repo

- Uses the **Wine dataset** instead of Iris.
- Logs more detailed metrics (F1, FPR, FNR, confusion‑matrix components).
- Configures Logstash with `codec => "plain"` and additional `grok` patterns to extract numeric fields.
- Confirms data is visible and explorable in Kibana Discover using the `logstash-training` data view.

This satisfies the requirement that the lab implementation is **not identical to the original repository** and demonstrates a working ELK‑based monitoring setup for a custom ML training run.
