% A_6.m
clear all; close all;

% Load dataset
data = load('Dataset2.mat');
X = data.X; % 100x2
N = size(X, 1); k = 4; D = size(X, 2);

% Parameters
beta_max = 50; beta_min = 0.1; alpha = 1.02;
beta = beta_max;

% Initialize centroids with k-means (more iterations for better spread)
rng(42);
idx = kmeans(X, k, 'MaxIter', 100, 'Replicates', 5);
Y_fmincon = zeros(k, D);
for j = 1:k
    Y_fmincon(j,:) = mean(X(idx == j, :));
end
disp('Initial Y_fmincon:');
disp(Y_fmincon);

% Annealing loop
iter = 0;
while beta > beta_min
    iter = iter + 1;
    P = zeros(N, k);
    for i = 1:N
        for j = 1:k
            dist = norm(X(i,:) - Y_fmincon(j,:))^2;
            P(i,j) = exp(-beta * dist);
        end
        P(i,:) = P(i,:) / sum(P(i,:));
    end
    
    obj_fun = @(Y_flat) compute_objective(Y_flat, X, P, beta, N, k, D);
    options = optimoptions('fmincon', 'MaxFunctionEvaluations', 1e6, ...
        'OptimalityTolerance', 1e-6, 'StepTolerance', 1e-6, ...
        'Display', 'iter', 'Algorithm', 'interior-point');
    
    nonlcon = @(Y_flat) centroid_separation(Y_flat, k, D, 1.0); % Increased to 1.0
    Y_flat = reshape(Y_fmincon, [], 1);
    [Y_flat_opt, fval] = fmincon(obj_fun, Y_flat, [], [], [], [], [], [], nonlcon, options);
    Y_fmincon = reshape(Y_flat_opt, k, D);
    
    if mod(iter, 10) == 0
        disp(['Iter ', num2str(iter), ', beta = ', num2str(beta)]);
        disp('Y_fmincon during annealing:');
        disp(Y_fmincon);
    end
    
    beta = beta / alpha;
end

% Final optimization (distortion only)
P_fmincon = zeros(N, k);
for i = 1:N
    dists = zeros(1, k);
    for j = 1:k
        dists(j) = norm(X(i,:) - Y_fmincon(j,:))^2;
    end
    [~, j_min] = min(dists);
    P_fmincon(i,j_min) = 1;
end
obj_fun_final = @(Y_flat) compute_distortion(Y_flat, X, P_fmincon, N, k, D);
options = optimoptions('fmincon', 'MaxFunctionEvaluations', 1e6, ...
    'OptimalityTolerance', 1e-6, 'StepTolerance', 1e-6, 'Display', 'iter');
Y_flat = reshape(Y_fmincon, [], 1);
[Y_flat_opt, ~] = fmincon(obj_fun_final, Y_flat, [], [], [], [], [], [], [], options);
Y_fmincon = reshape(Y_flat_opt, k, D);

% Final hard clustering
P_fmincon = zeros(N, k);
for i = 1:N
    dists = zeros(1, k);
    for j = 1:k
        dists(j) = norm(X(i,:) - Y_fmincon(j,:))^2;
    end
    [~, j_min] = min(dists);
    P_fmincon(i,j_min) = 1;
end

% Distortion-only objective
obj_fmincon = 0;
for i = 1:N
    [~, j_max] = max(P_fmincon(i,:));
    obj_fmincon = obj_fmincon + (1/N) * norm(X(i,:) - Y_fmincon(j_max,:))^2;
end

disp('Final Y_fmincon:');
disp(Y_fmincon);
disp('obj_fmincon:');
disp(obj_fmincon);
disp('Max probabilities:');
disp(max(P_fmincon, [], 2));

% Save and plot
save('A6_results.mat', 'Y_fmincon', 'P_fmincon', 'obj_fmincon', 'X');
figure(2); scatter(X(:,1), X(:,2), 10, 'b.'); hold on;
scatter(Y_fmincon(:,1), Y_fmincon(:,2), 100, 'r*', 'LineWidth', 2);
title('fmincon DA Clustering'); xlabel('X1'); ylabel('X2');
saveas(gcf, 'A6_plot.png'); hold off;

% Objective function (annealing)
function J = compute_objective(Y_flat, X, P, beta, N, k, D)
    Y = reshape(Y_flat, k, D);
    J_dist = 0; J_entropy = 0;
    for i = 1:N
        for j = 1:k
            dist = norm(X(i,:) - Y(j,:))^2;
            J_dist = J_dist + (1/N) * P(i,j) * dist;
            J_entropy = J_entropy + (1/N) * P(i,j) * log(P(i,j) + eps);
        end
    end
    J = J_dist + (1/beta) * J_entropy;
end

% Distortion-only objective (final step)
function J = compute_distortion(Y_flat, X, P, N, k, D)
    Y = reshape(Y_flat, k, D);
    J_dist = 0;
    for i = 1:N
        for j = 1:k
            dist = norm(X(i,:) - Y(j,:))^2;
            J_dist = J_dist + (1/N) * P(i,j) * dist;
        end
    end
    J = J_dist;
end

% Constraint function
function [c, ceq] = centroid_separation(Y_flat, k, D, min_dist)
    Y = reshape(Y_flat, k, D);
    c = [];
    for i = 1:k-1
        for j = i+1:k
            dist = norm(Y(i,:) - Y(j,:))^2;
            c = [c; min_dist^2 - dist];
        end
    end
    ceq = [];
end