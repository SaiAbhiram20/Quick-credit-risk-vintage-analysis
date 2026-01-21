#!/usr/bin/env python
# coding: utf-8

# Build a machine learning model to predict if an applicant is 'good' or 'bad' credit risk, different from other tasks, the definition of 'good' or 'bad' is not given. You should use some techique, such as vintage analysis to construct you label. Also, unbalance data problem is a big problem in this task.

# Import

# In[1]:


import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_)
import matplotlib.pyplot as plt


# In[2]:


import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


# Read

# In[4]:


#Reading credit record file:
credit_record = pd.read_csv('C:/Users/user/Downloads/credit_record.csv')
#Reading application record file:
application_record = pd.read_csv('C:/Users/user/Downloads/application_record.csv')


# In[5]:


credit_record


# In[6]:


application_record


# Combine credit and application

# In[7]:


df = application_record.merge(credit_record, how='left', on='ID')
df


# Check for null values

# In[8]:


df.isnull().sum()


# Impute missing values

# In[9]:


df.OCCUPATION_TYPE.fillna("Unknown", inplace=True)
df.MONTHS_BALANCE.fillna(0, inplace = True)
df.STATUS.fillna(0, inplace = True)


# In[10]:


df.isnull().sum()


# In[11]:


df


# Make dictionary of status

# In[12]:


stat = {'C': -1, 'X': -2, 0:0, 1:1, 2:2, 3:3, 4:4, 5:5}
df.STATUS = df.STATUS.map(stat)
df


# Analyse dataframe

# In[13]:


df.info()


# In[14]:


car = df.groupby('FLAG_OWN_CAR').FLAG_OWN_CAR.count()
car


# In[15]:


df.groupby('FLAG_OWN_CAR').FLAG_OWN_CAR.count().plot.bar(ylim=0)
plt.show()


# In[16]:


land = df.groupby('FLAG_OWN_REALTY').FLAG_OWN_REALTY.count()
land


# In[17]:


df.groupby('FLAG_OWN_REALTY').FLAG_OWN_REALTY.count().plot.bar(ylim=0)
plt.show()


# In[18]:


income = df.groupby('NAME_INCOME_TYPE').NAME_INCOME_TYPE.count()
income


# In[19]:


df.groupby('NAME_INCOME_TYPE').NAME_INCOME_TYPE.count().plot.bar(ylim=0)
plt.show()


# In[20]:


df.CNT_FAM_MEMBERS = df.CNT_FAM_MEMBERS.astype(int)

family = df.groupby('CNT_FAM_MEMBERS').CNT_FAM_MEMBERS.count()
family


# In[21]:


df.groupby('CNT_FAM_MEMBERS').CNT_FAM_MEMBERS.count().plot.bar(ylim=0)
plt.show()


# Create INCOME column

# In[22]:


df['INCOME'] = 0


# In[23]:


income = []

for i in range(len(df)):
    if df.NAME_INCOME_TYPE[i] == "Pensioner" or df.NAME_INCOME_TYPE[i] == "Student":
        value = 0
    else:
        value = 1
    income.append(value)

df.INCOME = income
df


# Create property column

# In[24]:


df['PROPERTY'] = 0


# In[25]:


property = []

for i in range(len(df)):
    if df.FLAG_OWN_CAR[i] == "Y" or df.FLAG_OWN_REALTY[i] == "Y":
        value = 1
    else:
        value = 0
    property.append(value)

df.PROPERTY = property
df


# Create label

# In[26]:


df['LABEL'] = 0


# In[27]:


label = []

for i in range(len(df)):
    if df.STATUS[i] < 1 and df.INCOME[i] == 1 and df.PROPERTY[i] == 1:
        value = 1
    else:
        value = 0
    label.append(value)

df.LABEL = label
df


# Analyse label

# In[28]:


label_good = df.LABEL.sum()
label_good


# In[29]:


label_good_percent = label_good / len(df)
label_good_percent


# In[30]:


df.groupby('LABEL').LABEL.count().plot.bar(ylim=0)
plt.show()

