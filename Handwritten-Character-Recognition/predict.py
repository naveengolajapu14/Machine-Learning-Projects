import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,classification_report,ConfusionMatrixDisplay

# Load the saved model
model = tf.keras.models.load_model("handwritten_digit_model.keras")

# Load test data
(_, _), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocessing
X_test = X_test / 255.0
X_test = X_test.reshape(-1, 28, 28, 1)

# Evaluate model
test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", test_accuracy * 100)
print("Test Loss:", test_loss)

# Predictions
pred = model.predict(X_test[:10])

for i in range(10):
    pred_digit = np.argmax(pred[i])
    print(f"Actual: {y_test[i]} | Predicted: {pred_digit}")

# Visualizing Predictions


plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)

    plt.imshow(X_test[i].reshape(28, 28), cmap="gray")

    p = np.argmax(pred[i])

    plt.title(f"Actual: {y_test[i]}\nPredicted: {p}")
    plt.axis("off")

plt.tight_layout()
plt.show()    


pred=model.predict(X_test,verbose=0)

y_pred=np.argmax(pred,axis=1)

for i in range(10):
    print(f"Actual: {y_test[i]} | Predicted: {y_pred[i]}")

print(f"New CM: \n")    

cm=confusion_matrix(y_test,y_pred)

'''A confusion matrix simply counts how many times each actual digit was predicted as each possible digit.'''

print("Confusion Matrix")
print(cm)

dis=ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)
dis.plot(cmap="Blues",values_format="d")
plt.title("MNIST Predictions")
plt.show()
print()
print("Classifiation report")

print(classification_report(
    y_test,
    y_pred,
    target_names=[str(i) for i in range(10)]
))
