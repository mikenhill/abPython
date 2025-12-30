import numpy as np
from random import random
from sklearn.linear_model import LinearRegression
import torch


def Add2 (array):
    X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
    y = np.dot(X, np.array([1, 2])) + 3
    reg = LinearRegression().fit(X, y)
    # x = torch.Tensors(array)
    
    print("ee")
    
    return array + 2


# This program prints Hello, world!
X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
Add2(X)
print('Hello, world!')

prices_list = [2.14, 1.21, 7.98, 3.98]
print(prices_list)

prices_array = np.array([2.14, 1.21, 7.98, 3.98])
print(prices_array)

prices_list = [2.14, 1.21, 7.98, 3.98]
prices_list.append(5.92)
print(prices_list)
first_item = prices_list[0]
print(first_item)
last_item = prices_list[-1]
print(last_item)
first_2_items = prices_list[:2]
print(first_2_items)
all_but_last = prices_list[:-1]
print(all_but_last)
list_len = len(prices_list)
print(list_len)

open_prices = [2.14, 1.21, 7.98, 3.98]
close_prices = [12.14, 11.21, 17.98, 13.98]
prices_arr = np.array([open_prices, close_prices])
print(prices_arr)
print(f"Prices shape {prices_arr.shape}")

reshaped = prices_arr.reshape(4, 2)
print(reshaped)

# Setting a Dictionary
stock_dict_1 = {
    "ticker": "AAPL",
    "name": "APPLE",
    "current_price": 400
}

stock_dict_2 = {
    "ticker": "TSLA",
    "name": "TESLA",
    "current_price": 550
}

print(stock_dict_1)
print(stock_dict_2)
print(f"Apples stock price is {stock_dict_1['current_price']}")

my_stocks = [stock_dict_1, stock_dict_2]
print(my_stocks)
print("")
print("The first stock ticker is: ", my_stocks[0]["ticker"])

# Storing lists in a Dictionary
prices_dict = {
    "opens": open_prices,
    "closes": close_prices
}

print(prices_dict)
print("The last open price is ", prices_dict["opens"][-1])


def add_prices(price_1, price_2):
    prices_sum = price_1 + price_2
    return prices_sum


aapl_price = 400
tsla_price = 550
added_prices = add_prices(aapl_price, tsla_price)
print(added_prices)


# Create a Class
class StockTracker():

    def __init__(self, name, price):
        self.name = name
        self.price = price
    
    def _random_generator(self):
        value = random()
        return value

    def multiply_by_random(self):
        return self.price * self._random_generator()

    
strader_aapl = StockTracker("APPLE", 400)
strader_goog = StockTracker("GOOGLE", 4000)    
# Calling a class instance - AAPL
print(strader_aapl.name)
# Calling a class instance - GOOG
print(strader_goog.price)
# Call class instance function
print(strader_goog.multiply_by_random())
