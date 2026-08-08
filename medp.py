import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols

#  Φόρτωση των δεδομένων
df = pd.read_csv('insurance.csv')
df['smoker_numeric'] = df['smoker'].apply(lambda x: 1 if x == 'yes' else 0)

# ---  ΠΕΡΙΓΡΑΦΙΚΗ ΣΤΑΤΙΣΤΙΚΗ ---
print("--- Περιγραφικά Μέτρα ---")
print(df.describe()) # Μέσος όρος, τυπική απόκλιση, κλπ.
print("\nΣυχνότητες για την περιοχή (Region):")
print(df['region'].value_counts())

# ---  ΓΡΑΦΗΜΑΤΑ  ---

# Α. Ιστόγραμμα για τη μεταβλητή Charges (Έλεγχος κατανομής)
plt.figure(figsize=(8, 5))
sns.histplot(df['charges'], kde=True, color='skyblue')
plt.title('Κατανομή Ασφαλιστικών Χρεώσεων')
plt.xlabel('Χρεώσεις ($)')
plt.ylabel('Συχνότητα')
plt.savefig('hist_charges.png') # Αποθήκευση γραφήματος
plt.show()

# Β. Boxplot για σύγκριση Χρεώσεων ανάλογα με το αν είναι καπνιστής
plt.figure(figsize=(8, 5))
sns.boxplot(x='smoker', y='charges', data=df, palette='Set2')
plt.title('Σύγκριση Χρεώσεων: Καπνιστές vs Μη Καπνιστές')
plt.savefig('boxplot_smoker.png')
plt.show()

# Γ. Πίνακας Συσχετίσεων (Heatmap)
# Επειδή φτιάξαμε το smoker_numeric στην αρχή, η εντολή select_dtypes
# θα το βρει ΑΥΤΟΜΑΤΑ! Δεν χρειάζεται να αλλάξεις κάτι άλλο εδώ.
corr = df.select_dtypes(include=[np.number]).corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Πίνακας Συσχέτισης')
plt.savefig('correlation_heatmap.png')
plt.show()

# ---  ΕΛΕΓΧΟΣ ΚΑΝΟΝΙΚΟΤΗΤΑΣ (Normality Test) ---
# Χρησιμοποιούμε Shapiro-Wilk για τις χρεώσεις
shapiro_test = stats.shapiro(df['charges'])
print(f"\nΈλεγχος Shapiro-Wilk για Charges: p-value = {shapiro_test[1]}")

# ---  ΕΛΕΓΧΟΣ ΥΠΟΘΕΣΕΩΝ (Hypothesis Testing) ---
#Οι χρεώσεις ΔΕΝ ακολουθούν κανονική κατανομή (p < 0.05) => μη παραμετρικό τεστ Mann-Whitney U για καπνιστές.
smoker_yes = df[df['smoker'] == 'yes']['charges']
smoker_no = df[df['smoker'] == 'no']['charges']

mw_stat, mw_p = stats.mannwhitneyu(smoker_yes, smoker_no)
print(f"Mann-Whitney U Test p-value: {mw_p}")

# ---  ΕΛΕΓΧΟΣ KRUSKAL-WALLIS  ---
# Ελέγχουμε αν υπάρχει διαφορά στις χρεώσεις ανά περιοχή
# Χρησιμοποιούμε Kruskal-Wallis επειδή η κατανομή δεν είναι κανονική

groups = [df[df['region'] == r]['charges'] for r in df['region'].unique()]

stat, p_value = stats.kruskal(*groups)

print("\nΑποτελέσματα Kruskal-Wallis:")
print(f"Statistic: {stat}, p-value: {p_value}")

if p_value < 0.05:
    print("Υπάρχει στατιστικά σημαντική διαφορά μεταξύ των περιοχών.")
else:
    print("Δεν υπάρχει στατιστικά σημαντική διαφορά μεταξύ των περιοχών.")

# --- 7. ΠΟΛΛΑΠΛΗ ΓΡΑΜΜΙΚΗ ΠΑΛΙΝΔΡΟΜΗΣΗ ---
X = df[['age', 'smoker_numeric', 'bmi']] 
y = df['charges']
X = sm.add_constant(X)
reg_model = sm.OLS(y, X).fit()

print(reg_model.summary())

# Γράφημα Παλινδρόμησης
plt.figure(figsize=(8, 5))
sns.regplot(x='age', y='charges', data=df, scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
plt.title('Γραμμική Παλινδρόμηση: Χρεώσεις σε σχέση με την Ηλικία')
plt.savefig('regression_plot.png')
plt.show()