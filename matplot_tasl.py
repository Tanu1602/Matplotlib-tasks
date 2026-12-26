from asyncio import Task
from xml.etree.ElementPath import find

from matplotlib import units
from matplotlib.streamplot import Grid
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sys


company_data = {
    'Name': ['Rahul', 'Pooja', 'Amit', 'Sneha', 'Vikram', 'Neha', 'Rohit', 'Anjali', 'Suresh', 'Kavita', 'Deepak ', 'Priya', 'Manish', 'Swati', 'Karan'],
    'Department': ['IT', 'HR', 'IT', 'Sales', 'IT', 'HR', 'Sales', 'IT', 'HR', 'Sales', 'IT', 'Sales', 'HR', 'IT ', 'Sales'],
    'Gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male'],
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 4, 7, 9],
    'Salary': [25000, 32000, 42000, 48000, 62000, 65000, 72000, 85000, 88000, 95000, 115000, 120000, 52000, 79000, 91000],
    'Projects': [2, 3, 4, 5, 7, 6, 8, 9, 10, 11, 14, 13, 5, 8, 10],
    'Rating': [3.2, 3.5, 3.8, 4.0, 4.2, 4.1, 4.5, 4.7, 4.6, 4.8, 4.9, 4.8, 3.9, 4.4, 4.6]}


df=pd.DataFrame(company_data)

# # Task 1.1 Pandas/NumPy Prep Sort df by 'Experience' in ascending order. Verify zero NaN values exist

sorting=df.sort_values(by="Experience",ascending=True)
print(sorting)

print(df.isnull().sum())

# Task 1.2 Core Plot Generate sns.lineplot(data=df, x='Experience', y='Salary')
# Task 1.3 Hue & Styling Add hue='Gender' with markers=True to compare Male vs Female trajectory lines.
# Task 1.4 Canvas & Layout Set sns.set_theme(style='whitegrid'), title='Task 01: Experience vs Salary Growth', ylabel='Salary (INR)'. 
# Task 1.5 Business Insight Interpret the chart: Is there a noticeable compensation divergence between genders across experience?

sns.set_theme(style='whitegrid')
plt.figure(figsize=(7,8))
sns.lineplot(data=df,x='Experience',y='Salary',hue='Gender',markers=True)
plt.title("Task 01:Experience vs Salary Growth,ylabel='Salary (INR)' )")
plt.xlabel("experience",fontsize=14)
plt.ylabel("Salary",fontsize=14)
plt.show()


# # QUESTION 02: PERFORMANCE RATING VS EXPERIENCE MULTI-VARIABLE

# # Task 2.1 Feature Engineering Use np.where(df['Rating'] >= 4.5, 'Eligible', 'Not Eligible') to create 'Bonus_Status' column.
# df['bonus_status']= np.where(df['Rating']>=4.5,'Eligible','Not Eligible' )
# print(df)

# # Task 2.2 Core Plot Generate sns.scatterplot(data=df, x='Experience', y='Rating').
# # Task 2.3 4-D Visualization Map hue='Department' (palette='Set1') and size='Salary' with size range (40, 250).
# # Task 2.4 Canvas & Legend Position legend outside plot bbox_to_anchor=(1.05, 1). Set y-limit to (3.0, 5.2).
# # Task 2.4 Canvas & Legend Position legend outside plot bbox_to_anchor=(1.05, 1). Set y-limit to (3.0, 5.2).

# plt.figure(figsize=(10,6))
# sns.scatterplot(data=df,x='Experience', y='Rating',hue='Department' , palette='Set1', size='Salary',sizes=(40, 250))
# plt.ylim(3.0, 5.2)
# plt.title("Task 02: Performance Rating vs Experience",fontsize=14,fontweight='bold')
# plt.xlabel("Experience",fontsize=12)
# plt.ylabel("Performance Rating",fontsize=12)
# plt.show()

# QUESTION 03: COMPLETED PROJECTS VS SALARY PREDICTIVE TREND
# Task 3.1  Statistical Metric : Compute Pearson correlation coefficient df['Projects'].corr(df['Salary']) and print it.
# correlation = df['Projects'].corr(df['Salary'])
# print(f"Correlation between Projects and Salary: {correlation}")

# # Task 3.2 Core Plot : Render sns.regplot(data=df, x='Projects', y='Salary', ci=95).
# # Task 3.3 Aesthetics : Style scatter points in 'navy' (alpha=0.7) and the fitted trendline in 'crimson' (lw=2).
# # Task 3.4 Grid & Labels :Add plt.grid(True, linestyle='--', alpha=0.5). Label axes clearly with units      
# #Task 3.5 Business Insight :  Does completing higher numbers of projects directly yield proportional salary increases?  

# plt.figure(figsize=(10,6))
# sns.regplot(data=df, x='Projects', y='Salary', ci=95, scatter_kws={'color': 'navy', 'alpha': 0.7}, line_kws={'color': 'crimson', 'lw': 2})
# plt.grid(True, linestyle='--', alpha=0.5)   
# plt.title("Task 03: Completed Projects vs Salary Predictive Trend", fontsize=14, fontweight='bold')
# plt.xlabel("Completed Projects", fontsize=12)
# plt.ylabel("Salary (INR)", fontsize=12)
# plt.show()

# QUESTION 04: DEPARTMENT-WISE AVERAGE SALARY BY GENDER
# Task 4.1 Pandas Aggregation : Compute df.groupby(['Department', 'Gender'])['Salary'].mean() and print the summary plt.table.
# Task 4.2 Core Plot : Create sns.barplot(data=df, x='Department', y='Salary', hue='Gender')
# Task 4.3 Styling & Cleanliness:Apply palette='Set2' and pass errorbar=None to eliminate error whiskers for clean bars.
# Task 4.4 Value Annotations Add text labels on top of each bar showing the exact average salary rounded to 0 decimals. 
# Task 4.5 Business Insight Which department offers the highest overall compensation, and where is the gender delta largest?

# summary = df.groupby(['Department', 'Gender'])['Salary'].mean()

# print("Department-wise Average Salary:")
# print(summary)

# plt.figure(figsize=(10, 6))
# ax =  sns.barplot(data=df,x='Department',y='Salary',hue='Gender',palette='Set2',errorbar=None )
# # Task 4.4: Value Annotations
# for container in ax.containers:
#     ax.bar_label(container, fmt='%.0f')
# plt.title("Task 04: Department-wise Average Salary by Gender", fontsize=14, fontweight='bold')
# plt.xlabel("Department", fontsize=12)       
# plt.ylabel("Average Salary (INR)", fontsize=12)
# plt.show()


# QUESTION 05: DEPARTMENT HEADCOUNT & DEMOGRAPHIC BREAKDOWN
# Task 5.1 Pandas Crosstab : Generate pd.crosstab(df['Department'], df['Gender']) and print the absolute counts.
# sum=pd.crosstab(df['Department'], df['Gender'])
# print("Department-wise Gender Distribution:")
# print(sum)

# Task 5.2 Core Plot : Build sns.countplot(data=df, x='Department', hue='Gender'). 
# Task 5.3 Sorting & Theme : Order bars by descending department frequency using order=df['Department'].value_counts().index.
# Task 5.4 Axis Formatting : Set y-axis label to 'Total Employee Headcount' and force integer y-ticks (1, 2, 3...). 
# Task 5.5 Business Insight : Identify the largest department and assess which unit exhibits the most balanced gender representation.


# plt.figure(figsize=(10, 6))
# sns.countplot(data=df, x='Department', hue='Gender', order=df['Department'].value_counts().index)
# plt.title("Task 05: Department Headcount & Demographic Breakdown", fontsize=14, fontweight='bold')
# plt.xlabel("Department", fontsize=12)
# plt.ylabel("Total Employee Headcount", fontsize=12)
# plt.xticks(rotation=45)
# plt.yticks(ticks=range(0, int(df['Department'].value_counts().max()) + 1))
# plt.show()      

# # QUESTION 06: SALARY SPREAD & FREQUENCY DISTRIBUTION 
# # Task 6.1 NumPy Percentiles Calculate np.percentile(df['Salary'], [25, 50, 75]) to find Q1, Median, and Q3. 
# q1, median, q3 = np.percentile(df['Salary'], [25, 50, 75])
# print(f"Q1 (25th percentile): {q1}")
# print(f"Median (50th percentile): {median}")
# print(f"Q3 (75th percentile): {q3}")

# Task 6.2 Core Plot Construct sns.histplot(data=df, x='Salary', bins=6, kde=True, color='purple'). 
# Task 6.3 Density Curve Ensure the smooth Kernel Density Estimation line overlays neatly above the frequency bars.
# Task 6.4 Mean Marker Line Draw a vertical dashed red reference line at the mean salary using plt.axvline(). 
# Task 6.5 Business Insight Is the salary distribution symmetric (normal) or positive/right-skewed toward top earners?

# plt.figure(figsize=(10, 6))
# sns.histplot(data=df, x='Salary', bins=6, kde=True, color='purple')
# plt.axvline(df['Salary'].mean(), color='red', linestyle='--', label=f'Mean: {df["Salary"].mean():.2f}')
# plt.title("Task 06: Salary Spread & Frequency Distribution", fontsize=14, fontweight='bold')
# plt.xlabel("Salary (INR)", fontsize=12)         
# plt.ylabel("Frequency", fontsize=12)
# plt.legend()    
# plt.show()


# QUESTION 07: PERFORMANCE RATING PROBABILITY DENSITY
# Task 7.1 Data Validation Confirm each department has sufficient observations for continuous density smoothing. 
counts=df['Department'].value_counts()
print("Department Counts:")
print(counts)
# Task 7.2 Core Plot Plot sns.kdeplot(data=df, x='Rating', hue='Department', fill=True, alpha=0.35). 
# Task 7.3 Color Harmony Apply a curated palette (e.g., 'tab10' or 'crest') with linewidth=2. 
# Task 7.4 Canvas Framing Set x-axis boundary to (2.5, 5.5) and label x='Performance Rating (1-5 Scale)'. 
# Task 7.5 Business Insight Which department's probability density wave peaks closest to the perfect 5.0 score?

# plt.figure(figsize=(10, 6))
# sns.kdeplot(data=df, x='Rating', hue='Department', fill=True, alpha=0.35, palette='tab10', linewidth=2)
# plt.xlim(2.5, 5.5)          
# plt.xlabel('Performance Rating (1-5 Scale)', fontsize=12)   
# plt.ylabel('Density', fontsize=12)
# plt.title("Task 07: Performance Rating Probability Density", fontsize=14, fontweight='bold')
# plt.show()  


# QUESTION 08: 5-NUMBER SUMMARY & SALARY OUTLIER DETECTION
# Task 8.1 IQR Computation For the IT department, calculate Q1, Q3, and IQR = Q3 - Q1 mathematically in Python. 
# Task 8.2 Core Plot Create sns.boxplot(data=df, x='Department', y='Salary', hue='Department', legend=False).
# Task 8.3 Whiskers & Palette Set palette='Pastel1' and set whis=1.5 to capture standard Tukey outlier fences. 
# Task 8.4 Mean Marker Enable showmeans=True to plot mean markers (triangles) alongside median bars. 
# Task 8.5 Business Insight Which department shows the widest salary dispersion (tallest box), and are any outliers visible?

IT_dept=df[df['Department'] == 'IT']['Salary']
Q1 = IT_dept.quantile(0.25)
Q3 = IT_dept.quantile(0.75)
IQR = Q3 - Q1
print(f"IT Department Salary - Q1: {Q1}, Q3: {Q3}, IQR: {IQR}")

plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='Department', y='Salary', hue='Department', palette  ='Pastel1', whis=1.5, showmeans=True)
plt.title("Task 08: 5-Number Summary & Salary Outlier Detection", fontsize =14, fontweight='bold')    
plt.xlabel("Department", fontsize=12)
plt.ylabel("Salary (INR)", fontsize=12)
plt.show()               

# QUESTION 09: GENDER-WISE SALARY PROBABILITY & QUARTILES
# Task 9.1 NumPy Dispersion Calculate separate standard deviations np.std() of salaries for Males and Females. 

# Task 9.2 Core Plot Plot sns.violinplot(data=df, x='Gender', y='Salary', inner='quartile'). 
# Task 9.3 Inner Quartiles Ensure 25%, 50% (median), and 75% quartile dashed lines are clearly visible inside the body. 
# Task 9.4 Palette & Aesthetic Use palette='muted' and adjust figure size to (7, 4.5) with tight_layout(). 
# Task 9.5 Business Insight At what specific salary band is the violin body widest for female vs male employees?

male_salary=df[df['Gender'] == 'Male']['Salary']
female_salary=df[df['Gender'] == 'Female']['Salary']        
male_std = np.std(male_salary)
female_std = np.std(female_salary)      

print(f"Male Salary Standard Deviation: {male_std:.2f}")        
print(f"Female Salary Standard Deviation: {female_std:.2f}")
plt.figure(figsize=(7, 4.5))    
sns.violinplot(data=df, x='Gender', y='Salary', inner='quartile', palette='muted')
plt.title("Task 09: Gender-wise Salary Probability & Quartiles", fontsize=14, fontweight='bold')
plt.xlabel("Gender", fontsize=12)       
plt.ylabel("Salary (INR)", fontsize=12)
plt.tight_layout()  
plt.show()


# QUESTION 10: NUMERIC FEATURE CORRELATION MATRIX
# Task 10.1 Correlation Matrix Generate corr_matrix = df[['Experience', 'Salary', 'Projects', 'Rating']].corr().round(2). 
corr_matrix = df[['Experience', 'Salary', 'Projects', 'Rating']].corr().round(2)
print("Correlation Matrix:")
print(corr_matrix)  

# Task 10.2 Upper Triangle Mask Create mask = np.triu(np.ones_like(corr_matrix, dtype=bool)) using NumPy.

mask=np.triu(np.ones_like(corr_matrix, dtype=bool))

# Task 10.3 Core Plot Render sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', vmin=-1, vmax=1).
# Task 10.4 Grid & Borders Add linewidths=1.5 and linecolor='white' to give distinct tile separation. 
# Task 10.5 Business Insight Which pair of metrics exhibits the strongest correlation (r > 0.90)? What does this imply for HR planning?

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', vmin=-1, vmax=1, linewidths=1.5, linecolor='white')
plt.title("Task 10: Numeric Feature Correlation Matrix", fontsize=14, fontweight='bold')
plt.show()  