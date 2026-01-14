# Deployment Guide

Production deployment guide for the Industrial Defect Inspection Platform.

## Overview

This guide covers deployment strategies for various environments:
- Docker Compose (simple deployments)
- Kubernetes (production scale)
- AWS ECS (cloud deployments)
- Edge devices (Jetson, RPi)

## Prerequisites

- Trained models in `outputs/` directory
- Docker and docker-compose installed
- (Optional) Kubernetes cluster for production
- (Optional) NVIDIA GPU with CUDA support

## Docker Compose Deployment

### Basic Deployment

```bash
# 1. Configure environment
cp .env.example .env
nano .env  # Edit configuration

# 2. Build and start
docker-compose up -d

# 3. Verify
curl http://localhost:8000/health

# 4. View logs
docker-compose logs -f
```

### GPU Support

```bash
# Start GPU-enabled service
docker-compose --profile gpu up -d inference-api-gpu

# Verify GPU usage
docker-compose exec inference-api-gpu nvidia-smi
```

### With Monitoring

```bash
# Start with Prometheus and Grafana
docker-compose --profile monitoring up -d

# Access services
# API: http://localhost:8000
# Prometheus: http://localhost:9999
# Grafana: http://localhost:3000
```

## Kubernetes Deployment

### 1. Create ConfigMap

```yaml
# config-map.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: defect-inspection-config
data:
  ENV: "production"
  LOG_LEVEL: "INFO"
  ENABLE_METRICS: "true"
  CACHE_SIZE: "100"
  DEVICE: "cuda"
```

### 2. Create Secret

```bash
kubectl create secret generic defect-inspection-secrets \
  --from-literal=api-key=your-secure-api-key
```

### 3. Create Deployment

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: defect-inspection-api
  labels:
    app: defect-inspection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: defect-inspection
  template:
    metadata:
      labels:
        app: defect-inspection
    spec:
      containers:
      - name: api
        image: your-registry/defect-inspection:latest
        ports:
        - name: http
          containerPort: 8000
        - name: metrics
          containerPort: 9090
        env:
        - name: API_KEY
          valueFrom:
            secretKeyRef:
              name: defect-inspection-secrets
              key: api-key
        envFrom:
        - configMapRef:
            name: defect-inspection-config
        volumeMounts:
        - name: models
          mountPath: /app/outputs
          readOnly: true
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 30
          timeoutSeconds: 5
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 10
          timeoutSeconds: 3
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
            nvidia.com/gpu: "1"
          limits:
            memory: "4Gi"
            cpu: "2000m"
            nvidia.com/gpu: "1"
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: models-pvc
```

### 4. Create Service

```yaml
# service.yaml
apiVersion: v1
kind: Service
metadata:
  name: defect-inspection-api
spec:
  selector:
    app: defect-inspection
  ports:
  - name: http
    port: 80
    targetPort: 8000
  - name: metrics
    port: 9090
    targetPort: 9090
  type: LoadBalancer
```

### 5. Create Ingress

```yaml
# ingress.yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: defect-inspection-ingress
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
spec:
  rules:
  - host: api.defect-inspection.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: defect-inspection-api
            port:
              number: 80
  tls:
  - hosts:
    - api.defect-inspection.example.com
    secretName: defect-inspection-tls
```

### 6. Deploy

```bash
kubectl apply -f config-map.yaml
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml
kubectl apply -f ingress.yaml

# Check status
kubectl get pods -l app=defect-inspection
kubectl logs -f deployment/defect-inspection-api
```

## AWS ECS Deployment

### 1. Push Image to ECR

```bash
# Login to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin \
  123456789012.dkr.ecr.us-east-1.amazonaws.com

# Build and push
docker build -t defect-inspection .
docker tag defect-inspection:latest \
  123456789012.dkr.ecr.us-east-1.amazonaws.com/defect-inspection:latest
docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/defect-inspection:latest
```

### 2. Create Task Definition

```json
{
  "family": "defect-inspection",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "2048",
  "memory": "4096",
  "containerDefinitions": [
    {
      "name": "api",
      "image": "123456789012.dkr.ecr.us-east-1.amazonaws.com/defect-inspection:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        {"name": "ENV", "value": "production"},
        {"name": "LOG_LEVEL", "value": "INFO"}
      ],
      "secrets": [
        {
          "name": "API_KEY",
          "valueFrom": "arn:aws:secretsmanager:us-east-1:123456789012:secret:api-key"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/defect-inspection",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      },
      "healthCheck": {
        "command": ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"],
        "interval": 30,
        "timeout": 5,
        "retries": 3,
        "startPeriod": 10
      }
    }
  ]
}
```

### 3. Create Service

```bash
aws ecs create-service \
  --cluster production \
  --service-name defect-inspection \
  --task-definition defect-inspection:1 \
  --desired-count 3 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-12345],securityGroups=[sg-12345],assignPublicIp=ENABLED}" \
  --load-balancers "targetGroupArn=arn:aws:elasticloadbalancing:...,containerName=api,containerPort=8000"
```

## Performance Tuning

### CPU-based Deployment

```yaml
resources:
  requests:
    memory: "2Gi"
    cpu: "2000m"
  limits:
    memory: "4Gi"
    cpu: "4000m"
```

### GPU-based Deployment

```yaml
resources:
  requests:
    memory: "4Gi"
    cpu: "2000m"
    nvidia.com/gpu: "1"
  limits:
    memory: "8Gi"
    cpu: "4000m"
    nvidia.com/gpu: "1"
```

## Scaling

### Horizontal Pod Autoscaling (K8s)

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: defect-inspection-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: defect-inspection-api
  minReplicas: 3
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

## Monitoring

### Prometheus ServiceMonitor

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: defect-inspection-metrics
spec:
  selector:
    matchLabels:
      app: defect-inspection
  endpoints:
  - port: metrics
    interval: 30s
```

## Security Checklist

- [ ] Set strong API_KEY
- [ ] Use HTTPS (TLS termination at load balancer)
- [ ] Limit CORS origins
- [ ] Set resource limits
- [ ] Use non-root containers
- [ ] Scan images for vulnerabilities
- [ ] Rotate secrets regularly
- [ ] Enable audit logging
- [ ] Use network policies (K8s)
- [ ] Enable pod security policies

## Troubleshooting

### Models not loading

```bash
# Check volume mounts
kubectl describe pod <pod-name>

# Check logs
kubectl logs <pod-name>

# Verify files in pod
kubectl exec -it <pod-name> -- ls -lh /app/outputs/
```

### High latency

```bash
# Check metrics
curl http://localhost:8000/metrics | grep inference_latency

# Check CPU/GPU usage
kubectl top pods

# Increase replicas
kubectl scale deployment defect-inspection-api --replicas=5
```

### OOM Errors

```bash
# Increase memory limits
kubectl patch deployment defect-inspection-api -p '{"spec":{"template":{"spec":{"containers":[{"name":"api","resources":{"limits":{"memory":"8Gi"}}}]}}}}'
```
