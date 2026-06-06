import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
tolerance = 1e-8


def cost_function(x, y, w, b):
    m = len(x)
    cost = 0
    
    for i in range(m):
        cost += (w*x[i] + b - y[i])**2
        
    cost /= 2*m
    
    return cost


def gradient(x, y, w, b):
    dj_dw = 0
    dj_db = 0
    m = len(x)
    
    for i in range(m):
        f = w*x[i] + b
        dj_dw += (f-y[i])*x[i]
        dj_db += (f-y[i])
    
    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db


def gradient_descent(x, y, alpha):
    w = 0
    b = 0                                                       # Set initial values for w, b
    old_cost = float('inf')
    iterations = 0
    
    while True:
        iterations += 1
        p, q = gradient(x, y, w, b)
        w -= alpha*p
        b -= alpha*q
        new_cost = cost_function(x, y, w, b)
           
        if (iterations)%100==0:
            all_w.append(w)
            all_b.append(b)                                     # This IF part is just to demonstrate behaviour of cost function
            all_cost.append(new_cost)        
            noofiterations.append(iterations)
            
        if abs(old_cost - new_cost) < tolerance:                # If changes in cost are very small, i.e. convergence, break the loop
            print(f"Converged after {iterations} iterations")
            break
        
        if iterations > 1000000:
            print(f"Maximum iterations reached. Please choose a different learning rate.")
            break
        
        old_cost = new_cost
        
    return w, b


print("Enter the feature of your choice")
feature = input()
print("Enter the label of your choice")
label = input()
print(f"Enter values for feature {feature}")                    # Taking input of Training Set
x = np.array(list(map(float, input().split())))
print(f"Enter the values for label {label}")
y = np.array(list(map(float, input().split())))
print("Enter learning rate")
alpha = float(input())

all_cost = []
noofiterations = []
all_w = []
all_b = []
w, b = gradient_descent(x, y, alpha)
yhat = w*x + b
print(f"w = {w}")                                              # After training, printing final values of w, b  
print(f"b = {b}")

plt.scatter(x, y)
plt.xlabel(f"{feature}")                                       # Scatter plot for displaying the training set
plt.ylabel(f"{label}")
plt.title("Training set")
plt.show()


plt.plot(x, yhat, label = "Prediction")
plt.scatter(x, y, label = "Training data")                
plt.xlabel(f"{feature}")                                       # Plot for displaying training set v/s predicted yhat values
plt.ylabel(f"{label} and Predicted Values (yhat)")
plt.legend()
plt.title("Training set v/s predicted values")
plt.show()

plt.plot(noofiterations, all_cost)                              # Plot displaying how cost decreases with gradient-descent iterations
plt.ylabel("Cost")                                   
plt.xlabel("Number of Iterations of Gradient-Descent")
plt.title("Behaviour of cost as number of gradient descent iterations increase")
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(all_w, all_b, all_cost)
ax.set_xlabel("w")                                              # Plot displaying how cost behaves with w, b
ax.set_ylabel("b")
ax.set_zlabel("Cost")
ax.set_title("Behaviour of cost v/s values of w and b")
plt.show()

print(f"Enter {feature}")
u = float(input())                                              # Using the model for predicting values
print(f"The predicted value of {label} is {w*u+b}")


