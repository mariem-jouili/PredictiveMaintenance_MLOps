
pipeline {
    agent any

    environment {
        IMAGE_NAME = 'ghcr.io/mariem-jouili/predictive-maintenance-api'
    }

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    stages {

        // ===== 1. Install dependencies =====
        stage('Install dependencies') {
            steps {
                sh '''
                    uv venv --python 3.12 --seed --clear venv
                    venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
                '''
            }
        }

        // ===== 2. Train the model =====
        stage('Train model') {
            steps {
                sh 'venv/bin/python ci/entrainer_ci.py'
            }
        }

        // ===== 3. Run automated tests =====
        stage('Run tests') {
            steps {
                sh 'venv/bin/python -m pytest tests/test_ci.py -v --junitxml=rapport.xml'
            }

            post {
                always {
                    junit 'rapport.xml'
                }
            }
        }

        // ===== 4. Build Docker image =====
        stage('Build Docker image') {
            steps {
                sh '''
                    docker build -f docker/Dockerfile \
                        -t "$IMAGE_NAME:jenkins-$BUILD_NUMBER" .
                '''
            }
        }

        // ===== 5. Publish image to GHCR =====
        stage('Publish to GHCR') {
            when {
                branch 'develop'
            }

            steps {
                withCredentials([
                    usernamePassword(
                        credentialsId: 'github-pat',
                        usernameVariable: 'GH_USER',
                        passwordVariable: 'GH_TOKEN'
                    )
                ]) {
                    sh '''
                        set +x
                        export DOCKER_CONFIG=$(mktemp -d)
                        trap 'rm -rf "$DOCKER_CONFIG"' EXIT

                        echo "$GH_TOKEN" | docker login ghcr.io \
                            -u "$GH_USER" --password-stdin

                        docker push "$IMAGE_NAME:jenkins-$BUILD_NUMBER"

                        docker logout ghcr.io
                    '''
                }
            }
        }
    }

    post {
        success {
            echo 'Pipeline completed successfully!'
        }

        failure {
            echo 'Pipeline failed. Check the logs.'
        }
    }
}
