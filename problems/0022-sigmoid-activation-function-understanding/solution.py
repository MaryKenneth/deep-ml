import math

def sigmoid(z: float) -> float:
    #Your code 
    return 1/(1 + math.exp(-z))