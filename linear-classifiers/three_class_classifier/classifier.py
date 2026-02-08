# Starter code for Winter 2025 DSC 240 MP1
import numpy as np

def run_train_test(training_input, testing_input):
    """
    Three-class linear classifier using pairwise discriminants.
    """
    # Parse training data
    header = training_input[0]
    D, N1, N2, N3 = int(header[0]), int(header[1]), int(header[2]), int(header[3])
    
    data = np.array(training_input[1:])
    class_A = data[0:N1]
    class_B = data[N1:N1+N2]
    class_C = data[N1+N2:N1+N2+N3]
    
    # Compute centroids
    mu_A = np.mean(class_A, axis=0)
    mu_B = np.mean(class_B, axis=0)
    mu_C = np.mean(class_C, axis=0)
    
    # Discriminant: w^T x + b = 0, where w = mu_i - mu_j, b = -0.5*(mu_i^2 - mu_j^2)
    # Classify as i if w^T x + b > 0
    def make_discriminant(mu_i, mu_j):
        w = mu_i - mu_j
        b = -0.5 * (np.dot(mu_i, mu_i) - np.dot(mu_j, mu_j))
        return w, b
    
    w_AB, b_AB = make_discriminant(mu_A, mu_B)  # >0 => A
    w_AC, b_AC = make_discriminant(mu_A, mu_C)  # >0 => A
    w_BC, b_BC = make_discriminant(mu_B, mu_C)  # >0 => B
    
    def classify(x):
        # First: A vs B
        if np.dot(w_AB, x) + b_AB >= 0:  # A or tie -> check A vs C
            if np.dot(w_AC, x) + b_AC >= 0:
                return 0  # A
            else:
                return 2  # C
        else:  # B -> check B vs C
            if np.dot(w_BC, x) + b_BC >= 0:
                return 1  # B
            else:
                return 2  # C
    
    # Parse testing data
    test_header = testing_input[0]
    T1, T2, T3 = int(test_header[1]), int(test_header[2]), int(test_header[3])
    test_data = np.array(testing_input[1:])
    
    # True labels: 0=A, 1=B, 2=C
    true_labels = np.array([0]*T1 + [1]*T2 + [2]*T3)
    pred_labels = np.array([classify(x) for x in test_data])
    
    # Per-class metrics (one-vs-all)
    tpr_list, fpr_list, err_list, acc_list, prec_list = [], [], [], [], []
    
    for c in [0, 1, 2]:
        tp = np.sum((true_labels == c) & (pred_labels == c))
        fn = np.sum((true_labels == c) & (pred_labels != c))
        fp = np.sum((true_labels != c) & (pred_labels == c))
        tn = np.sum((true_labels != c) & (pred_labels != c))
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        acc = (tp + tn) / (tp + tn + fp + fn)
        err = (fp + fn) / (tp + tn + fp + fn)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        tpr_list.append(tpr)
        fpr_list.append(fpr)
        acc_list.append(acc)
        err_list.append(err)
        prec_list.append(prec)
    
    return {
        "tpr": float(np.mean(tpr_list)),
        "fpr": float(np.mean(fpr_list)),
        "error_rate": float(np.mean(err_list)),
        "accuracy": float(np.mean(acc_list)),
        "precision": float(np.mean(prec_list))
    }
