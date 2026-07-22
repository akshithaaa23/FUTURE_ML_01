from src.predict import predict_sales

sample = {
    "Year": 2018,
    "Month": 5,
    "Day": 20,
    "Category_Office Supplies": 1,
    "Category_Technology": 0,
    "Sub-Category_Appliances": 0,
    "Sub-Category_Art": 0,
    "Sub-Category_Binders": 1,
    "Sub-Category_Bookcases": 0,
    "Sub-Category_Chairs": 0,
    "Sub-Category_Copiers": 0,
    "Sub-Category_Envelopes": 0,
    "Sub-Category_Fasteners": 0,
    "Sub-Category_Furnishings": 0,
    "Sub-Category_Labels": 0,
    "Sub-Category_Machines": 0,
    "Sub-Category_Paper": 0,
    "Sub-Category_Phones": 0,
    "Sub-Category_Storage": 0,
    "Sub-Category_Supplies": 0,
    "Sub-Category_Tables": 0,
    "Region_East": 0,
    "Region_South": 1,
    "Region_West": 0,
    "Ship Mode_Same Day": 0,
    "Ship Mode_Second Class": 1,
    "Ship Mode_Standard Class": 0,
    "Segment_Corporate": 1,
    "Segment_Home Office": 0
}

prediction = predict_sales(sample)

print(f"Predicted Sales: {prediction:.2f}")