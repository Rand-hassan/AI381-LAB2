# Azure Cost Comparison

## Overview

This document compares two deployment options for the Churn Prediction API on Azure:

1. Azure Kubernetes Service (AKS) with two small nodes, an Azure Load Balancer, and Azure Monitor.
2. Azure Container Apps using the Consumption plan with scale-to-zero enabled.

All prices are estimates in USD based on the Azure Pricing Calculator. No Azure resources were created.

## Monthly Cost Estimate

| Service | Configuration / Assumption | Estimated Monthly Cost |
|---|---|---:|
| AKS Virtual Machines | 2 × D2 v2 Linux VMs, 730 hours | $213.16 |
| Managed Disks | 2 × Standard HDD S4 (32 GB) | $3.07 |
| Azure Load Balancer | 1 rule + assumed 1,000 GB data processed | $23.25 |
| Azure Monitor | Approximately 5 GB/month of auxiliary log ingestion | $0.25 |
| **AKS Total** | **Two nodes + Load Balancer + monitoring** | **$239.73** |
| Azure Container Apps | Consumption plan, 1 million requests/month, scale-to-zero | **$0.00** |

## Pricing Assumptions

### AKS

- Region: East US.
- Two Linux D2 v2 virtual machines, each with 2 vCPUs and 7 GB RAM.
- 730 hours per month.
- Two Standard HDD S4 managed disks.
- One Standard Load Balancer rule.
- 1,000 GB of processed data assumed for the Load Balancer estimate.
- Azure Monitor log ingestion estimated at approximately 5 GB per month.
- AKS cluster management uses the Standard tier with the No SLA option.

### Azure Container Apps

- Region: East US 2.
- Consumption plan with Pay-as-you-go pricing.
- One million requests per month.
- 0.1 seconds execution time per request.
- 0.25 vCPU and 1 GiB memory.
- Scale-to-zero enabled; no minimum replicas.
- The estimated usage falls within the calculator's free allowances, resulting in an estimated monthly cost of $0.00.

The Container Apps estimate does not include additional services or networking costs that may apply. The $0.00 estimate is based on the selected workload and free allowances, not a guarantee that every deployment will be free.

## When Does Each Option Make Sense?

AKS is a better choice when the application requires greater control over Kubernetes resources, deployment configuration, networking, and scaling across multiple services. It is also suitable when the team needs a Kubernetes environment for complex production workloads, although it has a higher fixed monthly cost because the virtual machines remain provisioned.

Azure Container Apps is a better choice for simpler containerized applications that experience variable or low traffic and benefit from scaling to zero. It reduces infrastructure management and can be more cost-effective for small workloads, especially when usage remains within the free allowances.

## Conclusion

Based on the selected pricing assumptions, Azure Container Apps has the lower estimated monthly cost at $0.00, compared with $239.73 for the AKS setup. For this small Churn Prediction API, Container Apps is a cost-effective option for a low-traffic deployment, while AKS provides more control and flexibility for Kubernetes-based production environments.

## Cloud CPU Benchmark – Option B

### Configuration
- Model: `qwen2.5:3b`
- Container image: `ghcr.io/rand-hassan/ai381-lab2-llm:21e22be`
- Resources: 2 vCPU / 4 GiB RAM
- Cost per hour: $0.216
- Requests: 1 per concurrency level
- Max tokens: 8
- Benchmark command:

```powershell
python -m llm.benchmark --base-url http://localhost:8003/v1 --model qwen2.5:3b --requests 1 --max-tokens 8 --cost-per-hour 0.216
```

### Results

| Concurrency | TTFT median (s) | TTFT worst (s) | Tokens/s (all requests) | Cost per 1M tokens |
|---|---:|---:|---:|---:|
| 1 | 48.20 | 48.20 | 0.0* | $2864.07 |
| 4 | 46.90 | 46.90 | 0.0* | $2858.09 |

*The displayed throughput is rounded to one decimal place. The actual throughput was non-zero.*

### Notes
This benchmark used a small sample of one request per concurrency level and a maximum of 8 generated tokens to reduce execution time on the CPU-limited container.

The concurrency-4 result should be interpreted as a limited sample, not a full four-request concurrent load test.

The cloud CPU benchmark used `qwen2.5:3b`, while the local GPU benchmark used `qwen3:4b-instruct`. Therefore, the results are not a direct model-to-model performance comparison.
