# Reconnaissance d’objets avec Deep Learning — COIL-100

## 1. Introduction et problématique

La classification d’objets sous changement d’angle exige des représentations visuelles qui conservent l’identité malgré les changements d’apparence. Ce projet compare des CNN de capacité différente sur COIL-100, un jeu contrôlé de 100 objets vus sous 72 rotations.

## 2. Objectifs

Construire un pipeline reproductible, comparer des CNN de base et des architectures résiduelles/denses/légères, sélectionner les modèles par validation et mesurer une seule fois les performances finales sur les vues réservées. La cible de 98–99 % est un objectif, pas un résultat acquis.

## 3. Dataset et protocole

COIL-100 contient 7 200 images couleur de 128 × 128 pixels, 72 vues par objet avec un pas de 5°. Les fichiers `objN__angle.png` encodent classe et angle. Les 12 vues à 0°, 30°,…, 330° constituent le test (1 200 images). Parmi les 60 autres vues, 12 rotations régulières constituent la validation et 48 le train effectif. Les manifestations sont par angle et disjointes, ce qui évite les vues test dans l’apprentissage. Une généralisation à d’autres objets ou environnements n’est pas testée.

## 4. Fondements et architectures

Une convolution applique des filtres partagés sur l’image, produisant des cartes d’activation. Une non-linéarité ReLU suit les convolutions; le pooling réduit la résolution et le coût. La classification utilise une projection vers 100 logits puis l’entropie croisée :

\[\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\log\frac{\exp(z_{i,y_i})}{\sum_{c=1}^{100}\exp(z_{i,c})}.\]

Les modèles prévus sont Custom CNN (baseline), LeNet-5, AlexNet adapté, VGG16, ResNet18/50, DenseNet121, MobileNetV3-Large et EfficientNet-B0. Le premier groupe comprend des variantes conçues localement; les cinq dernières architectures utilisent Torchvision et peuvent recevoir des poids ImageNet. Les têtes de classification sont adaptées à 100 sorties.

Le nombre de paramètres mesuré avec ces têtes COIL-100 est : Custom CNN 414 596; LeNet-5 69 656; AlexNet adapté 3 045 796; VGG16 134 670 244; ResNet18 11 227 812; ResNet50 23 712 932; DenseNet121 7 056 356; MobileNetV3-Large 4 330 132; EfficientNet-B0 4 135 648. Le Custom CNN sert de baseline simple; LeNet est compact mais peu profond; AlexNet introduit des convolutions plus larges; VGG16 offre une profondeur élevée avec un coût mémoire très important; ResNet18/50 facilite l’optimisation profonde via les connexions résiduelles; DenseNet réutilise les caractéristiques et limite le nombre de paramètres; MobileNetV3 et EfficientNet visent un compromis calcul/accuracy.

## 5. Prétraitement et entraînement

Les images sont redimensionnées en 128 × 128, converties en tenseurs RGB et normalisées dans [-1, 1]. Rotation affine légère et variation de couleur ne s’appliquent qu’au train. Le pipeline propose Adam, AdamW, SGD avec momentum, réduction du taux sur plateau, clipping, checkpoint de validation et arrêt anticipé. Les graines sont centralisées. L’exécution choisit CUDA si disponible, sinon CPU.

## 6. Résultats expérimentaux

Le Custom CNN a été entraîné sur 4 800 images pendant 23 époques, avec arrêt anticipé. Le meilleur checkpoint a été sélectionné sur la validation complète à l’époque 16 : 99,92 % (1 199/1 200). L’entraînement a duré 426,96 secondes selon l’historique Colab.

Après cette sélection, l’évaluation unique sur les 1 200 images test donne :

| Architecture | Accuracy test | Précision macro | Rappel macro | F1 macro | Top-5 | Paramètres | Temps train | Inférence mesurée |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 99,75 % | 99,77 % | 99,75 % | 99,75 % | 100 % | 414 596 | 426,96 s | 17,22 ms/image (CPU local) |

Le modèle classe correctement 1 197 images sur 1 200. Les trois erreurs concernent les objets 37 et 51 à 90°, et l’objet 65 à 270°; les autres angles test atteignent 100 %. L’évaluation test a été faite après le choix par validation. Les huit autres architectures n’ayant pas été entraînées, le Custom CNN est le seul modèle mesuré ici et ne peut pas être déclaré meilleur que les architectures non évaluées.

Le tableau, les prédictions, la matrice de confusion et les courbes d’entraînement sont générés dans `reports/metrics/` et `reports/figures/` depuis les fichiers de métriques réels.

## 7. Ablation et explicabilité

Le pipeline permet de comparer l’augmentation, les optimiseurs et le transfert de poids. Une campagne complète doit contrôler le seed, les partitions, la résolution et le budget d’entraînement. Grad-CAM fournit une carte de localisation fondée sur les gradients pour expliquer les activations du modèle; des visualisations de filtres, activations et embeddings peuvent compléter l’analyse. Ces études nécessitent des checkpoints entraînés et leurs figures sont créées lors des expériences.

## 8. Discussion, limites et perspectives

La machine locale de développement avait Python 3.11.15, 4 processeurs logiques, environ 11,6 GiB de mémoire et aucun CUDA. Le Custom CNN a été entraîné séparément sur Colab; l’inférence rapportée ci-dessus a été chronométrée sur le CPU local et n’est pas une mesure GPU. L’entraînement des huit autres architectures, Optuna, les ablations et les répétitions multi-seed restent à faire. Les poids ImageNet ne sont pas inclus. COIL-100 est équilibré et acquis sur fond contrôlé; ces performances ne se transposent pas directement à des photos naturelles. La diversité de scènes, d’éclairage et d’objets reste limitée.

## 9. Conclusion

Le pipeline a produit une baseline Custom CNN à 99,75 % sur le test réservé, après sélection par validation. Ce résultat est mesuré sur une seule architecture; la comparaison complète reste nécessaire avant de conclure sur la meilleure architecture globale.

## Références

Voir les références vérifiables listées dans le [README](../README.md#références).
