# Cloud networking

A VPC (Virtual Private Cloud) is your own private network inside the cloud. In AWS a VPC belongs to one region; in Google Cloud a VPC is global and its subnets are regional.

A subnet is public when its route table sends internet traffic (0.0.0.0/0) to an internet gateway. Private subnets have no direct route from the internet. Servers in private subnets reach the internet through a NAT gateway, which only allows outbound connections.

Security groups are stateful firewalls attached to instances and only contain allow rules. Network ACLs are stateless firewalls attached to subnets and can contain both allow and deny rules.

A load balancer spreads incoming requests across many servers and stops sending traffic to servers that fail their health checks. A Layer 7 load balancer understands HTTP and can route by URL path; a Layer 4 load balancer only looks at IP addresses and ports.

DNS translates names like example.com into IP addresses. A CDN caches copies of content close to users so pages load faster around the world.
