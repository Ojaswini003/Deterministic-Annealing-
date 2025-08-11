% A_6.m
clear all; close all;

% Load dataset
data = load('Dataset2.mat');
X = data.X; % 100x2
N = size(X, 1); k = 4; D = size(X, 2);

% Parameters
beta_max = 50; beta_min = 0.01; alpha = 1.02;
beta = beta_max;

% Initialize centroids distinctly
rng(42);
idx = kmeans(X, k, 'MaxIter', 10, 'Replicates', 3); % Pre-cluster to avoid collapse
Y_fmincon = zeros(k, D);
for j = 1:k
    Y_fmincon(j,:) = mean(X(idx == j, :));
end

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
        'OptimalityTolerance', 1e-3, 'Display', 'iter', 'Algorithm', 'interior-point');
    Y_flat = reshape(Y_fmincon, [], 1);
    [Y_flat_opt, fval] = fmincon(obj_fun, Y_flat, [], [], [], [], [], [], [], options);
    Y_fmincon = reshape(Y_flat_opt, k, D);
    
    % Debugging: Check centroid spread
    if mod(iter, 10) == 0
        disp(['Iter ', num2str(iter), ', beta = ', num2str(beta)]);
        disp(Y_fmincon);
    end
    
    beta = beta / alpha;
end

% Final hard clustering
beta_final = 1000; % Even higher for sharper probabilities
P_fmincon = zeros(N, k);
for i = 1:N
    for j = 1:k
        dist = norm(X(i,:) - Y_fmincon(j,:))^2;
        P_fmincon(i,j) = exp(-beta_final * dist);
    end
    P_fmincon(i,:) = P(i,:) / sum(P(i,:)); % Use last P for consistency
end
% Distortion-only objective
obj_fmincon = 0;
for i = 1:N
    [~, j_max] = max(P_fmincon(i,:));
    obj_fmincon = obj_fmincon + (1/N) * norm(X(i,:) - Y_fmincon(j_max,:))^2;
end

% Save and plot
save('A6_results.mat', 'Y_fmincon', 'P_fmincon', 'obj_fmincon', 'X');
figure(2); scatter(X(:,1), X(:,2), 10, 'b.'); hold on;
scatter(Y_fmincon(:,1), Y_fmincon(:,2), 100, 'r*', 'LineWidth', 2);
title('fmincon DA Clustering'); xlabel('X1'); ylabel('X2');
saveas(gcf, 'A6_plot.png'); hold off;

% Objective function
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