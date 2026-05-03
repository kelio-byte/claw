import pickle

with open('datasets/drugbank/full_data_all_folds/test_arr.pkl','rb') as f:
    test_data = pickle.load(f)

print(type(test_data[0]))
df = test_data[0]
print(df.columns.tolist())