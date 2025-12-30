# Student Dropout Early Warning System

## Overview

This project implements a data-driven early warning system to identify students who are at risk of dropping out. The system is designed using domain knowledge from education analytics and combines temporal feature engineering with interpretable machine learning models.

Rather than relying solely on raw performance metrics, the project focuses on student behavior over time, such as attendance consistency, engagement patterns, and academic performance trends.

---

## Problem Statement

Student dropout is rarely a sudden event. It is typically preceded by observable behavioral and academic signals, including:

- Declining class attendance
- Reduced assignment submission
- Deteriorating academic performance
- Sustained periods of disengagement

The objective of this project is to detect these warning signals early and classify students as either **Safe** or **At Risk**, enabling timely academic intervention.

---

## Dataset Description

The dataset consists of weekly records for each student, including:

- Attendance information
- Assignment submission status
- Test scores
- Week index within the academic term

Each row represents one student’s performance in a specific week.

---

## Feature Engineering

Weekly data is aggregated into student-level features using domain-informed logic. The following features are computed:

| Feature Name | Description |
|-------------|------------|
| attendance_rate | Overall attendance ratio across all weeks |
| submission_rate | Proportion of assignments submitted |
| test_score_trend | Linear trend (slope) of test scores over time |
| max_consecutive_absences | Longest streak of low-attendance weeks |

All feature engineering logic is implemented in `src/feature_engineering.py` to ensure modularity and reusability.

---

## Dropout Risk Definition

Since explicit dropout labels are not available, risk labels are defined using domain rules:

A student is labeled **At Risk (1)** if:

- Attendance rate is below 65% **and** test score trend is negative  
  **OR**
- The student has three or more consecutive low-attendance weeks

Otherwise, the student is labeled **Safe (0)**.

This approach reflects real-world early warning systems used in academic institutions.

---

## Model Training

Two machine learning models are trained:

### Logistic Regression
- Provides interpretability
- Enables analysis of feature impact
- Useful for policy-level decisions

### Random Forest
- Captures non-linear relationships
- Models feature interactions
- Achieves higher predictive performance

This dual-model approach balances explainability and accuracy.

---

## Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- Confusion Matrix

Recall is prioritized because failing to identify an at-risk student is more harmful than incorrectly flagging a safe student.

---

## Risk Scoring

Model probabilities are converted into a 0–100 risk score to support prioritization and intervention planning. Students are categorized into Low, Medium, or High risk bands based on their scores.

---

## Project Structure

