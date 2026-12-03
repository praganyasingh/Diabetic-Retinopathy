# DR Screening: Explainable AI for Diabetic Retinopathy (Rural Focus)

A diabetic retinopathy (DR) screening tool for low-resource settings.

- **Model:** EfficientNet-B0 (224×224), binary output: *Referable DR* or *Not Referable*
- **Training data:** EyePACS-derived dataset 
- **Test data:** Messidor (a different hospital and camera, so the test score reflects real-world generalization)
- **Also included:** image-quality gate, Grad-CAM explainability, symptoms/treatment/complications per result, age/gender analytics dashboard, village → PHC → hospital referral network

This is a screening aid, not a diagnosis. Every result needs confirmation by an ophthalmologist.


**Why binary, not 5 grades?** Your dataset only has 0/1 labels (not referable / referable). This also matches how many deployed screening tools work, since the decision a health worker needs is "refer or don't". The limitation: the model can't say how severe a referable case is or how urgent. The clinical guidance in `src/clinical_info.py` says this explicitly and leaves staging to the ophthalmologist.

**Why Messidor for testing?** Testing on more EyePACS images only shows the model works on EyePACS. A different dataset shows whether it generalizes to other cameras and populations, which matters for a rural clinic.

**Why kappa for choosing the best checkpoint?** Plain accuracy rewards always predicting the majority class. Kappa discounts that.

**Why check patients across splits?** Each patient has two eyes (`_left`, `_right`) that look alike. If one eye is in training and the other in validation, scores look better than they should. The prep script reports any overlap in the provided split.

**Explainability.** Grad-CAM shows where the model looked. A second "bright regions" overlay is included but clearly labeled as an unvalidated heuristic. It is not a lesion detector.

**Image-quality gate.** Runs before the model, so a blurry, dark, or glared photo is rejected instead of getting a confident-looking result.

**Referral network.** `src/referral_network.py` builds a village → PHC → hospital graph with `networkx`: shortest-path routing for referable patients, betweenness centrality to find overloaded PHCs, and community detection for screening-camp catchment areas. The graph is **synthetic** (invented names and distances). Replace it with real facility data before using it for anything beyond a demo.

**No email feature.** Reports are downloaded directly. If you add emailing later, load credentials from environment variables, never from source code.
