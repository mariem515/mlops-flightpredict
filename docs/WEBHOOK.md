# Webhook Jenkins

Jenkins est configure localement sur le port 8080.

Le relais GitHub CLI transmet les evenements push
vers le point d'entree /github-webhook/ de Jenkins.

Commande de lancement :

gh webhook forward --repo=mariem515/mlops-flightpredict --events=push --url=http://localhost:8080/github-webhook/

Le relais doit rester actif pendant la demonstration.
