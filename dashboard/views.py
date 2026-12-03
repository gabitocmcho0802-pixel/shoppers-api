"""Views rendering the four dashboard pages."""

from django.shortcuts import render

MONTH_CHOICES = [
    ("Feb", "Febrero"),
    ("Mar", "Marzo"),
    ("May", "Mayo"),
    ("June", "Junio"),
    ("Jul", "Julio"),
    ("Aug", "Agosto"),
    ("Sep", "Septiembre"),
    ("Oct", "Octubre"),
    ("Nov", "Noviembre"),
    ("Dec", "Diciembre"),
]

VISITOR_TYPE_CHOICES = [
    ("Returning_Visitor", "Visitante recurrente"),
    ("New_Visitor", "Visitante nuevo"),
    ("Other", "Otro"),
]


def index_view(request):
    return render(request, "dashboard/index.html", {"active_page": "index"})


def dataset_view(request):
    return render(request, "dashboard/dataset.html", {"active_page": "dataset"})


def train_view(request):
    return render(request, "dashboard/train.html", {"active_page": "train"})


def predict_view(request):
    return render(
        request,
        "dashboard/predict.html",
        {
            "active_page": "predict",
            "months": MONTH_CHOICES,
            "visitor_types": VISITOR_TYPE_CHOICES,
        },
    )
