# B1. Problem Formulation

## (a) Machine Learning Problem

This is a regression problem because the goal is to predict a number, which is items_sold.

Target Variable:
- items_sold

Input Features:
- promotion_type  
- store_size  
- location_type  
- monthly footfall  
- competition density  
- customer demographics  
- weekends and festivals  
- month or season  
- past sales data  

Regression is suitable because items sold is a continuous numerical value.

## (b) Why items_sold is better than revenue

Items sold is a better target than revenue because revenue can be misleading.

Example:  
Selling 50 expensive jackets may generate more revenue than selling 300 t-shirts, but the second promotion moved more products.

Since the goal is measuring promotion effectiveness, items sold is a better measure.

Principle:
The target variable should match the real business objective.

## (c) Alternative to one global model

Instead of one model for all stores, I would use segmented models:

- Urban store model  
- Semi-urban store model  
- Rural store model  

Reason:
Different locations may respond differently to promotions.

Example:
Urban stores may respond well to Loyalty Points, while rural stores may respond better to Flat Discounts.

---

# B2. Data and EDA Strategy

## (a) Joining data

Join tables using keys:

- transactions + store attributes using store_id  
- transactions + promotion details using promotion_id  
- transactions + calendar using transaction_date  

Final dataset:

One row = one store for one month under one promotion.

Example:

Store 12 | December | BOGO | 800 items sold

Aggregations:

- Monthly items sold  
- Monthly footfall  
- Average basket size  
- Promotion days count  
- Competition density  
- Festival count

## (b) EDA

1. Promotion vs sales bar chart  
Check which promotions perform better.

2. Sales by location boxplot  
Compare urban, semi-urban and rural behavior.

3. Correlation heatmap  
Find relationships between features and sales.

4. Monthly sales trend line  
Check seasonality like higher December sales.

5. Promotion frequency distribution  
Check imbalance in promotion usage.

## (c) 80% no-promotion imbalance

This may bias the model toward learning “no promotion” patterns.

Problems:
- Weak learning of promotion effects  
- Biased predictions

Solutions:
- Balance data  
- Use weighting  
- Evaluate promoted cases separately  
- Create stronger promotion-related features

---

# B3. Model Evaluation and Deployment

## (a) Train-test split

Use time-based split.

Example:

Train = first 30 months  
Test = last 6 months

Random split is inappropriate because it causes data leakage.

Metrics:

RMSE  
Measures prediction error in items sold.

MAE  
Shows average size of errors.

R²  
Shows how much sales variation the model explains.

## (b) Explaining recommendations

Use feature importance.

December recommendation (Loyalty Points) may be influenced by:

- Festival season  
- High footfall  
- Holiday demand

March recommendation (Flat Discount) may be influenced by:

- Lower demand  
- Higher competition  
- Different customer behavior

Same store, different month means different inputs, so recommendations can change.

## (c) Deployment

Step 1: Save model

joblib.dump(model,'promotion_model.pkl')

Step 2: Monthly prediction process

- Collect new monthly data  
- Apply same preprocessing  
- Load saved model  
- Generate recommendations for all stores

Example:

Store 12 → Loyalty Points  
Store 20 → BOGO

Step 3: Monitor model

Track:

- RMSE  
- MAE  
- Sales outcomes  
- Data drift

Retrain when:

- Errors increase  
- Customer behavior changes  
- Promotions stop performing well  
- New patterns appear