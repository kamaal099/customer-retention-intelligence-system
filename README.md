# 💳 Customer Retention Intelligence System

An end-to-end machine learning application that predicts customer churn and provides actionable retention strategies through an interactive web interface.

---

## 🚀 Overview

Customer churn is a critical business problem. This project builds a complete ML pipeline to:

* Predict whether a customer is likely to churn
* Estimate churn probability
* Provide business-driven retention strategies
* Deliver predictions through a user-friendly web app

---

## 🧠 Problem Statement

Businesses lose significant revenue when customers leave.
The goal of this project is to:

> Identify high-risk customers early and take preventive actions.

---

## 🛠 Tech Stack

* Python
* Scikit-learn
* Streamlit
* Pandas & NumPy

---

## Reproduce the benchmark

Download [Churn_Modelling.csv](https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv) and save it alongside train.py. The benchmark file has SHA-256 `3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0`.

The replacement random forest uses 200 trees and a stratified 80/20 split with seed 42. On 2,000 held-out customers, the existing app cutoff (>0.40) yielded **85.35% accuracy, 66.96% churn precision, 55.28% churn recall and 0.850 ROC-AUC**. It missed about 45% of churners. See [metrics.json](metrics.json).

Training fits a one-hot encoder on the 8,000 training rows and saves it with the classifier. The app reads the country and gender choices from that encoder and passes the selected strings directly to the pipeline. The original model and mapping were unavailable, so this run cannot verify earlier results.

---

## 💡 Features

* 🔍 Predict churn probability
* ⚠️ Identify high-risk customers
* 📊 Display probability scores
* 💡 Suggest retention strategies:

  * Senior benefits
  * Premium services
  * Engagement campaigns
  * Discounts & loyalty rewards

---

## 🖥️ Application

Built using Streamlit:

* Clean UI
* Interactive inputs
* Real-time predictions

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
python train.py Churn_Modelling.csv
streamlit run app.py
```

---

## 📁 Project Structure

```
customer-retention-intelligence-system/
│
├── app.py
├── train.py
├── metrics.json
├── requirements.txt
├── README.md
├── LICENSE
```

---

## 🚧 Future Improvements

* Improve churn recall using class balancing (SMOTE)
* Hyperparameter tuning
* Add model explainability (SHAP / feature importance UI)
* Deploy on cloud (Streamlit Cloud / Render)

---

## 🧠 Key Learning

This project highlights an important real-world lesson:

> The best model is not always the most complex one —
> it is the one that is reliable, deployable, and maintainable.

---

## 📌 Conclusion

This project demonstrates:

* End-to-end ML workflow
* Shared preprocessing for training and inference
* Deployment-focused thinking
* Real-world problem solving

---

## 🚀 Author

Built with focus on practical machine learning and deployment-ready systems.
