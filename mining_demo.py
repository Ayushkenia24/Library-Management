import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, mean_squared_error
from mlxtend.frequent_patterns import apriori, association_rules


BASE_DIR = Path(__file__).resolve().parent
books = pd.read_csv(BASE_DIR / "books.csv")
users = pd.read_csv(BASE_DIR / "users.csv")
transactions = pd.read_csv(BASE_DIR / "transactions.csv")

transactions["Issue_Date"] = pd.to_datetime(transactions["Issue_Date"])
transactions["Return_Date"] = pd.to_datetime(transactions["Return_Date"])
transactions["return_days"] = (transactions["Return_Date"] - transactions["Issue_Date"]).dt.days


# 1) Classification: frequent vs non-frequent reader
borrow_counts = transactions.groupby("User_ID").size().reset_index(name="total_borrows")
avg_return_days = transactions.groupby("User_ID")["return_days"].mean().reset_index(name="avg_return_days")
features = users.merge(borrow_counts, on="User_ID").merge(avg_return_days, on="User_ID")
features["reader_type"] = features["total_borrows"].apply(lambda x: "Frequent" if x >= 4 else "NonFrequent")

le_membership = LabelEncoder()
le_target = LabelEncoder()
features["membership_encoded"] = le_membership.fit_transform(features["Membership_Type"])
features["target"] = le_target.fit_transform(features["reader_type"])

X = features[["Age", "membership_encoded", "total_borrows", "avg_return_days"]]
y = features["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)
preds = clf.predict(X_test)
print("\n=== Classification Report ===")
print(classification_report(y_test, preds, zero_division=0))


# 2) Clustering: group users by borrowing behavior
cluster_data = features[["Age", "total_borrows", "avg_return_days"]]
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
features["cluster"] = kmeans.fit_predict(cluster_data)
print("\n=== User Clusters ===")
print(features[["User_ID", "Name", "total_borrows", "cluster"]])


# 3) Apriori: frequent book combinations
basket_df = (
    transactions.merge(books[["Book_ID", "Title"]], on="Book_ID")
    .pivot_table(index="User_ID", columns="Title", aggfunc="size", fill_value=0)
)
# Convert counts to 0/1 flags (robust alternative to DataFrame.applymap)
basket_df = (basket_df > 0).astype(int)
frequent_itemsets = apriori(basket_df.astype(bool), min_support=0.2, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)
print("\n=== Apriori Rules ===")
if rules.empty:
    print("No strong rules found with current threshold.")
else:
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])


# 4) Linear Regression: predict future demand by month
monthly = transactions.groupby(transactions["Issue_Date"].dt.to_period("M")).size().reset_index(name="demand")
monthly["Issue_Date"] = monthly["Issue_Date"].dt.to_timestamp()
monthly = monthly.sort_values("Issue_Date")
monthly["month_index"] = range(1, len(monthly) + 1)
monthly["exam_season"] = monthly["Issue_Date"].dt.month.isin([3, 6, 9, 12]).astype(int)
monthly["previous_month_borrows"] = monthly["demand"].shift(1).fillna(monthly["demand"].mean())

X_reg = monthly[["month_index", "exam_season", "previous_month_borrows"]]
y_reg = monthly["demand"]
model = LinearRegression()
model.fit(X_reg, y_reg)
reg_pred = model.predict(X_reg)

print("\n=== Regression ===")
print("RMSE:", mean_squared_error(y_reg, reg_pred) ** 0.5)

next_row = pd.DataFrame(
    [
        {
            "month_index": monthly["month_index"].max() + 1,
            "exam_season": 0,
            "previous_month_borrows": monthly["demand"].iloc[-1]
        }
    ]
)
print("Predicted next month demand:", round(float(model.predict(next_row)[0]), 2))
