
# Missing-Sensor Forecast with Location Selection via Node-Parameter Iterative Pruning


This repository contains the code for our VLDB submission.

---

## **Environment Setup**

To set up the environment, install the following dependencies:

```bash
pip install easydict==1.10 numpy==1.26.4 pandas==1.5.3 torch==1.13.1 tqdm==4.64.1
```

---

## **Data**

Data is in the <https://pan.baidu.com/s/13FNCcxHFFNKdhgFF2ptYww> with the passcode 1234 

The dataset should be placed in the following directory:



```
data/{dataset}
```

Replace `{dataset}` with the name of your dataset.

---

## **Reproducibility**

The configuration file can be found at:

```
model/STSF.yaml
```

---

## **Usage**

### **Run in Terminal**
To run the experiment, execute:

```bash
bash slurm_{dataset}.sh
```

Replace `{dataset}` with the appropriate dataset name.

### **Training Modes**
- **Train with a pre-trained model:** Enable the `--pretrain` flag.  
  This can significantly **improve performance**.
  
- **Train without a pre-trained model:** Disable the `--pretrain` flag.  
  This **reduces training time** but may lead to a decrease in performance.

---

