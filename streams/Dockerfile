FROM maven:3.9-eclipse-temurin-17 AS build
WORKDIR /build
COPY pom.xml .
COPY src ./src
RUN mvn -B -q package

FROM eclipse-temurin:17-jre
COPY --from=build /build/target/fraud-streams-1.0.0.jar /app.jar
USER 1000
ENTRYPOINT ["java", "-jar", "/app.jar"]
