        return {"available":False,"reason":"Not enough historical hourly observations to build a stable baseline."}
    latest=pd.DataFrame([{c:current.get(c) for c in cols}])
    if latest.isna().any(axis=None):
        return {"available":False,"reason":"Some current weather variables are unavailable."}
    scaler=StandardScaler()
    x=scaler.fit_transform(frame[cols])
    model=IsolationForest(n_estimators=160, contamination=0.04, random_state=42)
    model.fit(x)
    x_now=scaler.transform(latest[cols])
    pred=int(model.predict(x_now)[0])
    raw=float(model.decision_function(x_now)[0])
    # This is a model-relative indicator, not a probability.
    return {"available":True,"is_anomaly":pred==-1,"score":round(raw,3),
            "samples":len(frame),"baseline":frame[cols].median().to_dict(),
            "current":latest.iloc[0].to_dict()}

def hazard_assessment(cur, daily):
    temp=safe_float(cur.get("temperature_2m"))
    hum=safe_float(cur.get("relative_humidity_2m"))
    rain=safe_float(cur.get("precipitation"))
    wind=safe_float(cur.get("wind_speed_10m"))
    gust=safe_float(cur.get("wind_gusts_10m"))
    pressure=safe_float(cur.get("pressure_msl"))
    d=daily or {}
    rain_day=safe_float((d.get("precipitation_sum") or [None])[0]) or 0
    wind_day=safe_float((d.get("wind_speed_10m_max") or [None])[0]) or wind or 0
    items=[]

    def add(name, score, evidence, limitation):
        score=int(max(0,min(100,score)))
        level="Elevated" if score>=65 else ("Watch" if score>=35 else "Low")
        items.append({"Hazard":name,"Indicator":score,"Status":level,
                      "Evidence":evidence,"Interpretation":limitation})

    # Transparent heuristic indicators. They are not official warning thresholds.
    flood= min(100, (rain_day/100)*55 + ((rain or 0)/30)*15)
    add("Heavy rainfall / flood context", flood,
