import sys

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures


class Model:
    def __init__(self):
        try:
            self.df=pd.read_csv("data.csv")


        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")


    def data_cleaning(self):
        try:
            self.X = self.df.drop(
                ['price', 'date', 'city', 'country'],
                axis=1
            )
            self.y = self.df['price']
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")


    def split_data(self):
        try:
            self.X_train,self.X_test,self.y_train,self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")


    def train_model(self):
        try:
            self.poly = PolynomialFeatures(degree=2)
            self.X_poly = self.poly.fit_transform(self.X_train)
            self.model = LinearRegression()
            self.model.fit(self.X_poly, self.y_train)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def test_model(self):
        try:
            self.y_pred = self.model.predict(self.poly.transform(self.X_test))
            print(self.y_pred)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")


    def save_model(self):
        try:
            joblib.dump(self.model, "polynomial_model.pkl")
            joblib.dump(self.poly, "polynomial_features.pkl")
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no: {er_line.tb_lineno} : due to: {er_msg} : reason: {er_ty}")


if __name__ == "__main__":
    model = Model()
    model.data_cleaning()
    model.split_data()
    model.train_model()
    model.test_model()
    model.save_model()

