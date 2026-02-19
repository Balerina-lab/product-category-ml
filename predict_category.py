import joblib

model = joblib.load("models/product_category_model.pkl")

print("Unesi naziv proizvoda (type 'exit' za izlaz):")

while True:
    title = input(">> ")

    if title.lower() == "exit":
        break

    prediction = model.predict([title])
    print("Predikovana kategorija:", prediction[0])
