#!/bin/bash
# capture_serveur.sh - À LANCER SUR LE SERVEUR WEB avant la campagne (sudo), arrêter avec Ctrl+C.
# Un fichier .pcap par heure, en-têtes seulement (assez pour les variables de flux).
# Usage : sudo ./capture_serveur.sh
sudo tcpdump -i any -n -s 128 -G 3600 -w "web-%Y%m%d-%H%M%S.pcap" 'tcp port 80 or tcp port 22'
