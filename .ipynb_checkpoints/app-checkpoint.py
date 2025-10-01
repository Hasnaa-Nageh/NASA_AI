{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "6cfd9a0c-49a4-4110-bf07-2cd42a5dc6ea",
   "metadata": {},
   "outputs": [],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "d3e30442-ef66-4a7e-9bb2-b9d1d0704e6a",
   "metadata": {},
   "outputs": [],
   "source": [
    "from fastapi import FastAPI\n",
    "import joblib\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "from datetime import datetime\n",
    "\n",
    "# ------------------------\n",
    "# Load models and features\n",
    "# ------------------------\n",
    "rfr = joblib.load(\"temperature_model.pkl\")   # Regressor model\n",
    "rfc = joblib.load(\"rain_model.pkl\")          # Classifier model\n",
    "\n",
    "feature_cols_temp = joblib.load(\"feature_cols_temp.pkl\")\n",
    "feature_cols_rain = joblib.load(\"feature_cols_rain.pkl\")\n",
    "\n",
    "# ------------------------\n",
    "# FastAPI app\n",
    "# ------------------------\n",
    "app = FastAPI()\n",
    "\n",
    "def preprocess_input(date_str, region):\n",
    "    \"\"\"\n",
    "    Preprocess user input (date + region) -> features DataFrame\n",
    "    \"\"\"\n",
    "    # 1) تحويل التاريخ\n",
    "    date = datetime.strptime(date_str, \"%Y-%m-%d\")\n",
    "    month = date.month\n",
    "    dayofyear = date.timetuple().tm_yday\n",
    "\n",
    "    month_sin = np.sin(2 * np.pi * month / 12)\n",
    "    month_cos = np.cos(2 * np.pi * month / 12)\n",
    "    doy_sin = np.sin(2 * np.pi * dayofyear / 365)\n",
    "    doy_cos = np.cos(2 * np.pi * dayofyear / 365)\n",
    "\n",
    "    # 2) one-hot للـ region\n",
    "    region_dict = {\"region_North\": 0, \"region_Middle\": 0, \"region_South\": 0}\n",
    "    if region in [\"North\", \"Middle\", \"South\"]:\n",
    "        region_dict[f\"region_{region}\"] = 1\n",
    "\n",
    "    # 3) return dict بالـ features المشتركة\n",
    "    features = {\n",
    "        \"month_sin\": month_sin,\n",
    "        \"month_cos\": month_cos,\n",
    "        \"doy_sin\": doy_sin,\n",
    "        \"doy_cos\": doy_cos,\n",
    "        \"region_North\": region_dict[\"region_North\"],\n",
    "        \"region_Middle\": region_dict[\"region_Middle\"],\n",
    "        \"region_South\": region_dict[\"region_South\"],\n",
    "    }\n",
    "    return features\n",
    "\n",
    "@app.post(\"/predict\")\n",
    "def predict(date: str, region: str):\n",
    "    # --------------------\n",
    "    # Preprocess input\n",
    "    # --------------------\n",
    "    base_features = preprocess_input(date, region)\n",
    "\n",
    "    # ---- Temperature ----\n",
    "    row_temp = {c: 0.0 for c in feature_cols_temp}\n",
    "    row_temp.update(base_features)\n",
    "    df_temp = pd.DataFrame([row_temp])[feature_cols_temp]\n",
    "    temp_pred = rfr.predict(df_temp)[0]\n",
    "\n",
    "    # ---- Rain ----\n",
    "    row_rain = {c: 0.0 for c in feature_cols_rain}\n",
    "    row_rain.update(base_features)\n",
    "    df_rain = pd.DataFrame([row_rain])[feature_cols_rain]\n",
    "    rain_pred = rfc.predict(df_rain)[0]\n",
    "    rain_proba = rfc.predict_proba(df_rain)[0][1]  # احتمال المطر\n",
    "\n",
    "    return {\n",
    "        \"date\": date,\n",
    "        \"region\": region,\n",
    "        \"predicted_temperature\": round(float(temp_pred), 2),\n",
    "        \"rain_status\": \"Rain\" if rain_pred == 1 else \"No Rain\",\n",
    "        \"rain_probability\": round(float(rain_proba), 2)\n",
    "    }\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "f25ae723-59ff-4266-9897-77b2e7a55dbd",
   "metadata": {},
   "outputs": [
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "INFO:     Started server process [7888]\n",
      "INFO:     Waiting for application startup.\n",
      "INFO:     Application startup complete.\n",
      "INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "INFO:     127.0.0.1:53208 - \"GET / HTTP/1.1\" 404 Not Found\n",
      "INFO:     127.0.0.1:53208 - \"GET /favicon.ico HTTP/1.1\" 404 Not Found\n"
     ]
    },
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "INFO:     Shutting down\n",
      "INFO:     Waiting for application shutdown.\n",
      "INFO:     Application shutdown complete.\n",
      "INFO:     Finished server process [7888]\n"
     ]
    }
   ],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()\n",
    "\n",
    "# Run the API inside Jupyter\n",
    "config = uvicorn.Config(app, host=\"127.0.0.1\", port=8000, reload=False)\n",
    "server = uvicorn.Server(config)\n",
    "await server.serve()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b3e39b2d-e3ba-4efb-8f52-b9ba67a1f023",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.7"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
