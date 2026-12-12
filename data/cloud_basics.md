# Cloud basics

Cloud computing means renting computers over the internet instead of buying them. You pay only for what you use, which turns a big upfront cost (CapEx) into a monthly bill (OpEx).

## Service models

IaaS (Infrastructure as a Service) gives you virtual machines, like Amazon EC2 or Google Compute Engine. You manage the operating system and everything above it.

PaaS (Platform as a Service) gives you a platform to run code, like Google App Engine. You manage only your code and data.

SaaS (Software as a Service) is finished software, like Gmail. You just use it.

## Regions and zones

A region is a geographic area, such as Mumbai. Each region has several availability zones, which are separate data centres with their own power and network. Running your app in at least two zones keeps it online if one data centre fails.

## Shared responsibility

The cloud provider secures the cloud itself: buildings, hardware and the virtualization layer. You secure what you put in the cloud: your data, user permissions, operating-system patches and firewall rules.
