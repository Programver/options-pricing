FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN g++ -std=c++11 -O2 -pthread main.cpp PayOff.cpp BlackScholes.cpp BinomialTree.cpp \
        HestonMonteCarlo.cpp HestonFDM.cpp Greeks.cpp -o pricer

EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
