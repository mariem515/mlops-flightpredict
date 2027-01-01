pipeline {
    agent any

    triggers {
        githubPush()
    }

    options {
        timestamps()
        timeout(time: 30, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '10'))
    }

    environment {
        IMAGE_NAME = 'ghcr.io/mariem515/mlops-flightpredict'
        VENV_DIR = '.venv-ci'
        CONTAINER_NAME = "flightpredict-jenkins-${env.BUILD_NUMBER}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install dependencies') {
            steps {
                sh '''
                    python3 -m venv ${VENV_DIR}
                    ${VENV_DIR}/bin/python -m pip install --upgrade pip
                    ${VENV_DIR}/bin/python -m pip install -r requirements-dev.txt
                '''
            }
        }

        stage('Train and export model') {
            steps {
                sh '${VENV_DIR}/bin/python -m ci.entrainer_ci'
            }
        }

        stage('Run automated tests') {
            steps {
                sh '${VENV_DIR}/bin/python -m pytest tests/ -v'
            }
        }

        stage('Build Docker image') {
            steps {
                sh "docker build -f docker/Dockerfile -t flightpredict:jenkins-${env.BUILD_NUMBER} ."
            }
        }

        stage('Test Docker container') {
            steps {
                sh '''
                    docker run -d --name ${CONTAINER_NAME} -p 127.0.0.1:18000:8000 flightpredict:jenkins-${BUILD_NUMBER}

                    ${VENV_DIR}/bin/python - <<'PY'
import json
import os
import subprocess
import time
import pandas as pd

container_name = os.environ["CONTAINER_NAME"]

for _ in range(30):
    check = subprocess.run(
        [
            "docker", "exec", container_name, "python", "-c",
            "import json, urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health')); assert d['model_loaded'] is True"
        ],
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        break
    time.sleep(2)
else:
    raise RuntimeError(f"API healthcheck failed: {check.stderr}")

row = pd.read_csv("data/processed/test.csv").iloc[0]
payload = row.drop("DELAYED").to_json()
subprocess.run(
    [
        "docker", "exec", "-i", container_name, "python", "-c",
        "import json, sys, urllib.request; "
        "data = sys.stdin.read().encode(); "
        "req = urllib.request.Request('http://127.0.0.1:8000/predict', data=data, headers={'Content-Type': 'application/json'}, method='POST'); "
        "res = json.load(urllib.request.urlopen(req)); "
        "assert res['prediction'] in (0, 1); "
        "assert 0 <= res['delay_probability'] <= 1; "
        "print(res)"
    ],
    input=payload,
    text=True,
    check=True,
)
PY
                '''
            }
        }

        stage('Publish image to GHCR') {
            when {
                branch 'develop'
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'ghcr-credentials',
                    usernameVariable: 'GHCR_USER',
                    passwordVariable: 'GHCR_TOKEN'
                )]) {
                    sh '''
                        echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin
                        docker tag flightpredict:jenkins-${BUILD_NUMBER} ${IMAGE_NAME}:latest
                        docker tag flightpredict:jenkins-${BUILD_NUMBER} ${IMAGE_NAME}:${GIT_COMMIT}
                        docker push ${IMAGE_NAME}:${GIT_COMMIT}
                        docker push ${IMAGE_NAME}:latest
                        docker logout ghcr.io
                    '''
                }
            }
        }
    }

    post {
        always {
            sh "docker rm -f ${CONTAINER_NAME} >/dev/null 2>&1 || true"
        }
    }
}
