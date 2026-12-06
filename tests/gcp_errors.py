"""What gcloud printed for failed starts and creates of the G2 VM on 2026-12-05 (from the run's output; the
project id is replaced by `p`). Each is the whole output of one call, as start.sh and create.sh see it."""

# A start in a zone without capacity: reason resource_availability.
STOCKOUT_START = """Starting instance(s) llm-evals-g2...
.....................................failed.
ERROR: (gcloud.compute.instances.start) ---
code: ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS
errorDetails:
- help:
    links:
    - description: Troubleshooting documentation
      url: https://cloud.google.com/compute/docs/resource-error
- localizedMessage:
    locale: en-US
    message: A g2-standard-8 VM instance with 1 nvidia-l4 accelerator(s) is currently
      unavailable in the us-east4-a zone. Alternatively, you can try your request
      again with a different VM hardware configuration or at a later time. For more
      information, see the troubleshooting documentation.
- errorInfo:
    domain: compute.googleapis.com
    metadatas:
      attachment: nvidia-l4:1
      vmType: g2-standard-8
      zone: us-east4-a
      zonesAvailable: ''
    reason: resource_availability
message: The zone 'projects/p/zones/us-east4-a' does not have enough
  resources available to fulfill the request.  'NULL:0/NULL:0/NULL:0 (state:STOCKOUT,
  sub-state:STOCKOUT, resource type:compute)'."""

# A create in a zone that does not offer the machine and accelerator: the same code and top message as a
# stockout, but reason configuration_availability.
UNSUPPORTED_CREATE = """ERROR: (gcloud.compute.instances.create) Could not fetch resource:
---
code: ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS
errorDetails:
- help:
    links:
    - description: Troubleshooting documentation
      url: https://cloud.google.com/compute/docs/resource-error
- localizedMessage:
    locale: en-US
    message: A g2-standard-8 VM instance with 1 nvidia-l4 accelerator(s) is not supported
      in the us-east1-d zone with your configuration.  Retry your request in a zone
      that supports the machine type and configuration you require. For more information,
      view the troubleshooting documentation.
- errorInfo:
    domain: compute.googleapis.com
    metadatas:
      attachment: nvidia-l4:1
      vmType: g2-standard-8
      zone: us-east1-d
      zonesAvailable: ''
    reason: configuration_availability
message: The zone 'projects/p/zones/us-east1-d' does not have enough
  resources available to fulfill the request.  '(resource type:compute)'."""

# A stockout with the code without _WITH_DETAILS, as the northamerica-northeast1 zones answered.
STOCKOUT_PLAIN_CODE = """ERROR: (gcloud.compute.instances.create) Could not fetch resource:
---
code: ZONE_RESOURCE_POOL_EXHAUSTED
errorDetails:
- help:
    links:
    - description: Troubleshooting documentation
      url: https://cloud.google.com/compute/docs/resource-error
- localizedMessage:
    locale: en-US
    message: A g2-standard-8 VM instance with 1 nvidia-l4 accelerator(s) is currently
      unavailable in the northamerica-northeast1-b zone. Alternatively, you can try
      your request again with a different VM hardware configuration or at a later
      time. For more information, see the troubleshooting documentation.
- errorInfo:
    domain: compute.googleapis.com
    metadatas:
      attachment: nvidia-l4:1
      vmType: g2-standard-8
      zone: northamerica-northeast1-b
      zonesAvailable: ''
    reason: resource_availability
message: The zone 'projects/p/zones/northamerica-northeast1-b' does
  not have enough resources available to fulfill the request.  Try a different zone,
  or try again later."""
